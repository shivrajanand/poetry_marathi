import csv
from pathlib import Path

try:
    from detect_ovi import detect_ovi
except ModuleNotFoundError as error:
    if error.name != "sanskrit_text":
        raise
    raise ModuleNotFoundError(
        "detect_ovi.py requires sanskrit_text.py, which is not available in this workspace."
    ) from error


BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "marathi_ovi_test_predictions.csv"
OUTPUT_CSV = BASE_DIR / "marathi_ovi_test_predictions_classified.csv"


def main():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Prediction file not found: {INPUT_CSV}")

    with INPUT_CSV.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"Prediction file has no header: {INPUT_CSV}")
        if "model_out" not in reader.fieldnames:
            raise ValueError(f"Prediction file must contain a 'model_out' column: {INPUT_CSV}")

        fieldnames = list(reader.fieldnames)
        result_columns = [
            "detected_is_ovi",
            "detected_rhyme_score",
            "detected_length_score",
            "detector_reason",
        ]
        fieldnames.extend(column for column in result_columns if column not in fieldnames)

        total = 0
        ovi_count = 0
        blank_count = 0

        with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()

            for row in reader:
                total += 1
                prediction = (row.get("model_out") or "").strip()
                if prediction:
                    result = detect_ovi(prediction)
                    is_ovi = bool(result["is_ovi"])
                    rhyme_score = result["rhyme_score"]
                    length_score = result["length_score"]
                    reason = result["reason"]
                else:
                    blank_count += 1
                    is_ovi = False
                    rhyme_score = ""
                    length_score = ""
                    reason = "No generated prediction."

                ovi_count += is_ovi
                row["detected_is_ovi"] = str(is_ovi)
                row["detected_rhyme_score"] = rhyme_score
                row["detected_length_score"] = length_score
                row["detector_reason"] = reason
                writer.writerow(row)

    percentage = (100 * ovi_count / total) if total else 0.0
    print(f"Classified predictions: {OUTPUT_CSV}")
    print(f"Ovi: {ovi_count}/{total} ({percentage:.2f}%)")
    if blank_count:
        print(f"Blank predictions counted as not Ovi: {blank_count}")


if __name__ == "__main__":
    main()
