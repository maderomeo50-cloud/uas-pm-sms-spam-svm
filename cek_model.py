import joblib

bundle = joblib.load("models/pipeline_model_utama.joblib")
pipe = bundle["pipeline"]
class_names = bundle["class_names"]

contoh_sms = [
    "Congratulations! You have won a free ticket. Call 0800123456 now!",
    "Hey, are we still meeting at campus this afternoon?",
    "URGENT! Claim your cash prize of $1000 today. Reply WIN."
]

preds = pipe.predict(contoh_sms)
print(f"Model: {bundle['model_name']}\n")
for teks, p in zip(contoh_sms, preds):
    label = class_names[int(p)].upper()
    print(f"[{label}] {teks}")