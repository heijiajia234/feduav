
# ========== CONFIG(可改) ==========
DATA_DIR  = r"./drone_train"      # 原始数据根目录：其下每个子文件夹名即类别，如 00..19
OUT_DIR   = r"./dronetrain" # 输出根目录：将创建 0..9 子目录
ALPHA     = 1                   # Dirichlet α：越小越不均匀，越大越均匀（0.1 很“尖”）
SEED      = 42                    # 随机种子(可复现)
MODE      = "copy"                # "copy" | "symlink" | "hardlink"
RECURSIVE = False                 # 是否递归收集各类别子目录内的所有文件
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}  # 空集合表示不过滤

from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple
import numpy as np
import random
import os
import shutil


# 固定 10 个输出文件夹名为 '0'..'9'
FOLDER_NAMES = [str(i) for i in range(10)]
N_CLIENTS = len(FOLDER_NAMES)  # 必须为 10


# ---------- 工具函数 ----------
def list_class_files(data_dir: Path, recursive: bool = False) -> Dict[str, List[Path]]:
    """扫描数据目录，返回 {class_name: [file1, file2, ...]}。类别名 = 子文件夹名。"""
    if not data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")
    class_to_files: Dict[str, List[Path]] = {}

    for p in sorted(data_dir.iterdir()):
        if not p.is_dir():
            continue
        cls = p.name
        if recursive:
            files = [f for f in p.rglob("*") if f.is_file()]
        else:
            files = [f for f in p.iterdir() if f.is_file()]
        if IMAGE_EXTS:
            files = [f for f in files if f.suffix.lower() in IMAGE_EXTS]
        if files:
            class_to_files[cls] = files

    if not class_to_files:
        raise RuntimeError(f"在 {data_dir} 下未发现按类别组织的子文件夹及图片文件。")
    return class_to_files


def _gumbel(rng: np.random.RandomState, size=None):
    """标准 Gumbel(0,1) 噪声。"""
    u = rng.uniform(low=1e-12, high=1.0 - 1e-12, size=size)
    return -np.log(-np.log(u))


def dirichlet_allocate_balanced(
    class_to_files: Dict[str, List[Path]],
    n_clients: int,
    alpha: float,
    rng: np.random.RandomState,
) -> List[List[Tuple[Path, str]]]:
    """
    带“全局几乎均衡(±1)”的分配器：
    - 对每个类别 c 采样 p_c ~ Dirichlet(alpha,...,alpha)。
    - 计算总样本 T，基础配额 base = T//K，余数 R = T%K。
    - 依据各客户端的“期望样本”选择 R 个客户端拿到 (base+1) 份，其余拿 base 份。
    - 逐样本用 Gumbel-Max 在“仍有余量”的客户端中抽样，直至分配完。
    返回：allocations[i] = [(file_path, class_name), ...]
    """
    allocations: List[List[Tuple[Path, str]]] = [[] for _ in range(n_clients)]

    # 1) 为每个类别采样概率向量
    class_probs: Dict[str, np.ndarray] = {}
    for cls in class_to_files.keys():
        class_probs[cls] = rng.dirichlet(alpha * np.ones(n_clients))

    # 2) 总样本与配额（±1 均衡）
    total_files = sum(len(v) for v in class_to_files.values())
    base = total_files // n_clients
    R = total_files % n_clients  # 有 R 个客户端拿到 (base+1)

    # 3) 依据期望量挑选 “+1” 的客户端
    expected = np.zeros(n_clients, dtype=float)
    for cls, files in class_to_files.items():
        p = class_probs[cls]
        expected += len(files) * p  # 线性期望

    extra_idx = np.argsort(-expected)[:R] if R > 0 else np.array([], dtype=int)
    remaining = np.full(n_clients, base, dtype=int)
    remaining[extra_idx] += 1  # 每个客户端的最终容量差距 ≤ 1

    # 4) 容量受限的 Gumbel-Max 逐样本分配
    for cls, files in class_to_files.items():
        files = list(files)
        rng.shuffle(files)  # 打乱该类文件顺序
        p = class_probs[cls]
        safe_p = np.clip(p, 1e-12, 1.0)  # 防止 log(0)

        for fp in files:
            mask = remaining > 0
            if not np.any(mask):
                i = int(np.argmin(remaining))
            else:
                scores = np.full(n_clients, -np.inf, dtype=float)
                scores[mask] = np.log(safe_p[mask]) + _gumbel(rng, size=mask.sum())
                i = int(np.argmax(scores))

            allocations[i].append((fp, cls))
            remaining[i] -= 1

    # 稳妥检查：所有容量应刚好用尽（全 0）
    remaining[remaining < 0] = 0
    return allocations


def _unique_target_path(dst: Path) -> Path:
    """若目标已存在，追加序号避免覆盖。"""
    if not dst.exists():
        return dst
    stem, suf = dst.stem, dst.suffix
    parent = dst.parent
    k = 1
    while True:
        cand = parent / f"{stem}__{k}{suf}"
        if not cand.exists():
            return cand
        k += 1


def materialize_split(
    allocations: List[List[Tuple[Path, str]]],
    out_dir: Path,
    mode: str = "copy",
) -> List[Counter]:
    """
    将分配结果落盘到 out_dir/<digit>/ 文件夹结构，直接放在区域子文件夹下。
    mode: "copy"(默认) | "symlink" | "hardlink"
    返回每个 digit 目录的类别计数 Counter。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: List[Counter] = []

    for idx, items in enumerate(allocations):
        folder_name = FOLDER_NAMES[idx]  # '0'..'9'
        target_dir = out_dir / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)
        counter = Counter()

        for src, cls in items:
            # 直接将图片放在区域目录下，而不是类别目录下
            dst = _unique_target_path(target_dir / src.name)

            if not dst.exists():
                if mode == "copy":
                    shutil.copy2(src, dst)
                elif mode == "symlink":
                    # 相对符号链接(Windows 需管理员/开发者模式)
                    rel = os.path.relpath(src, start=target_dir)
                    os.symlink(rel, dst)
                elif mode == "hardlink":
                    os.link(src, dst)
                else:
                    raise ValueError("mode 仅支持 'copy' | 'symlink' | 'hardlink'")

            counter[cls] += 1

        stats.append(counter)

    return stats


def print_summary(stats: List[Counter]) -> None:
    """打印每个数字文件夹(0~9)的样本总数、主要类别(Top-1)和 Top-3。"""
    print("\n====== 分配结果汇总(仅打印，不保存CSV) ======")
    for idx, counter in enumerate(stats):
        folder_name = FOLDER_NAMES[idx]
        total = sum(counter.values())
        if total == 0:
            print(f"{folder_name}: 空")
            continue
        dom_cls, dom_cnt = max(counter.items(), key=lambda kv: kv[1])
        ratio = dom_cnt / total
        top3 = ", ".join(f"{k}:{v}" for k, v in counter.most_common(3))
        print(
            f"{folder_name}: 总数={total} | 主要类别={dom_cls} ({dom_cnt}, {ratio:.2%}) | Top3: {top3}"
        )


# ---------- 主流程 ----------
def main():
    # 固定随机性
    random.seed(SEED)
    np.random.seed(SEED)
    rng = np.random.RandomState(SEED)

    data_dir = Path(DATA_DIR).expanduser().resolve()
    out_dir  = Path(OUT_DIR).expanduser().resolve()

    # 1) 收集数据
    class_to_files = list_class_files(data_dir, recursive=RECURSIVE)

    # 2) 基于 Dirichlet 概率 + 容量约束 进行分配（保证每个文件夹数量相差最多 1）
    allocations = dirichlet_allocate_balanced(
        class_to_files=class_to_files,
        n_clients=N_CLIENTS,
        alpha=ALPHA,
        rng=rng,
    )

    # 3) 落盘
    stats = materialize_split(allocations, out_dir=out_dir, mode=MODE)

    # 4) 打印每个文件夹(0~9)主要类别
    print_summary(stats)


if __name__ == "__main__":
    main()
