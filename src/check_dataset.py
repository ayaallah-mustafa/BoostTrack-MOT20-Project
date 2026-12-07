from pathlib import Path
import configparser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "MOT20"

def check_sequence(sequence_path):
    print(f"\n{'=' * 50}")
    print(f"Sequence: {sequence_path.name}")
    print("=" * 50)

    images_path = sequence_path / "img1"
    gt_path = sequence_path / "gt" / "gt.txt"
    det_path = sequence_path / "det" / "det.txt"
    seqinfo_path = sequence_path / "seqinfo.ini"

    # Count images
    if images_path.exists():
        images = list(images_path.glob("*.jpg"))
        print(f"Images found: {len(images)}")
    else:
        print("Images folder missing!")

    # Ground Truth
    if gt_path.exists():
        print("Ground Truth: Found")
    else:
        print("Ground Truth: Not found")

    # Detection file
    if det_path.exists():
        print("Detection file: Found")
    else:
        print("Detection file: Not found")

    # Sequence information
    if seqinfo_path.exists():
        config = configparser.ConfigParser()
        config.read(seqinfo_path)

        if "Sequence" in config:
            info = config["Sequence"]
            print(f"Image width: {info.get('imWidth')}")
            print(f"Image height: {info.get('imHeight')}")
            print(f"Frame rate: {info.get('frameRate')}")
            print(f"Sequence length: {info.get('seqLength')}")

    print("Check completed.")

def main():
    for split in ["train", "test"]:
        split_path = DATA_ROOT / split

        print(f"\n\n######## {split.upper()} ########")

        if not split_path.exists():
            print(f"{split} folder not found!")
            continue

        sequences = sorted(
            folder for folder in split_path.iterdir()
            if folder.is_dir()
        )

        for sequence in sequences:
            check_sequence(sequence)

if __name__ == "__main__":
    main()