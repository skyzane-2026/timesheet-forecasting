from pathlib import Path

raw_dir = Path("data/raw")

if not raw_dir.exists():
    print(f"❌ 目录不存在: {raw_dir.absolute()}")
else:
    print(f"📁 data/raw/ 目录下的所有 .xlsx 和 .xls 文件:")
    files = list(raw_dir.glob("*.xlsx")) + list(raw_dir.glob("*.xls"))
    if not files:
        print("   (无 Excel 文件)")
    for f in sorted(files):
        print(f"   - {f.name}")