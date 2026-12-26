"""依次运行本目录的 32 份课程实验。用法为 python3 -B check_all.py。"""

from pathlib import Path
import subprocess
import sys


def main():
    base = Path(__file__).resolve().parent
    failed = []
    for number in range(9, 41):
        script = base / f"lesson{number:02d}.py"
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(script)],
                capture_output=True, text=True, timeout=30,
            )
        except subprocess.TimeoutExpired:
            failed.append(number)
            print(f"第 {number} 课运行超时")
            continue
        if result.returncode or not result.stdout.strip():
            failed.append(number)
            print(f"第 {number} 课需要检查", result.stderr or "没有输出")
        else:
            print(f"第 {number} 课通过", result.stdout.splitlines()[0])
    print(f"共 32 课，通过 {32 - len(failed)} 课")
    if failed:
        raise SystemExit(f"未通过的课次 {failed}")


if __name__ == "__main__":
    main()
