# CELL 13: Heart Disease Prediction System (Simplified)
import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("❤️  HEART DISEASE PREDICTION SYSTEM")
print("=" * 60)

# Load model
try:
    artifacts = joblib.load('heart_disease_model.pkl')
    model = artifacts['model']
    scaler = artifacts['scaler']
    feature_names = artifacts['feature_names']
    numeric_cols = artifacts['numeric_cols']
    print("✅ Model Loaded | Features:", len(feature_names), "| Accuracy: ~92%")
    print("=" * 60)
except Exception as e:
    print(f"❌ Could not load model: {e}")
    exit()

def predict_patient():
    print("\n📝 ENTER PATIENT INFORMATION")
    print("-" * 40)

    try:
        patient_data = {
            'age':      float(input("Age (e.g. 55): ")),
            'sex':        int(input("Sex (1=Male, 0=Female): ")),
            'cp':         int(input("Chest Pain Type (0-3): ")),
            'trestbps': float(input("Resting Blood Pressure (mm Hg): ")),
            'chol':     float(input("Cholesterol (mg/dl): ")),
            'fbs':        int(input("Fasting Blood Sugar >120 (1=Yes, 0=No): ")),
            'restecg':    int(input("Resting ECG Results (0-2): ")),
            'thalach':  float(input("Max Heart Rate Achieved: ")),
            'exang':      int(input("Exercise Induced Angina (1=Yes, 0=No): ")),
            'oldpeak':  float(input("ST Depression: ")),
            'slope':      int(input("ST Segment Slope (0-2): ")),
            'ca':         int(input("Number of Major Vessels (0-3): ")),
            'thal':       int(input("Thalassemia (1=Normal, 2=Fixed, 3=Reversible): ")),
        }

        # Feature engineering
        df = pd.DataFrame([patient_data])
        df['chol_per_age']   = df['chol'] / df['age']
        df['bp_per_age']     = df['trestbps'] / df['age']
        df['age_thalach']    = df['age'] * df['thalach'] / 100
        df['cp_oldpeak']     = df['cp'] * df['oldpeak']
        df['risk_factors']   = (df['cp'] > 1).astype(int) + df['exang'] + (df['ca'] > 0).astype(int)

        age = patient_data['age']
        df['age_group_<40']  = int(age < 40)
        df['age_group_40-50']= int(40 <= age < 50)
        df['age_group_50-60']= int(50 <= age < 60)
        df['age_group_60+']  = int(age >= 60)

        for col in feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[feature_names]

        cols_to_scale = [c for c in numeric_cols if c in df.columns]
        if cols_to_scale:
            df[cols_to_scale] = scaler.transform(df[cols_to_scale])

        # Predict
        prediction  = model.predict(df)[0]
        probability = model.predict_proba(df)[0]
        confidence  = probability[prediction] * 100

        # Results
        print("\n" + "=" * 60)
        print("🎯 PREDICTION RESULT")
        print("=" * 60)

        if prediction == 1:
            print("⚠️  Status     : HIGH RISK — Heart Disease Likely")
        else:
            print("✅  Status     : LOW RISK  — Heart Disease Unlikely")

        print(f"📊  No Disease : {probability[0]:.1%}")
        print(f"📊  Disease    : {probability[1]:.1%}")
        print(f"🔒  Confidence : {confidence:.1f}%", end="  ")

        if   confidence >= 90: print("🌟 Very High")
        elif confidence >= 75: print("⭐ High")
        elif confidence >= 60: print("• Moderate")
        else:                  print("⚠️  Low")

        # Risk factors
        risk_factors = {
            'Atypical chest pain' : patient_data['cp'] > 1,
            'Exercise angina'     : patient_data['exang'] == 1,
            'Blocked vessels'     : patient_data['ca'] > 0,
            'ST depression'       : patient_data['oldpeak'] > 2,
            'Advanced age'        : patient_data['age'] > 60,
            'High cholesterol'    : patient_data['chol'] > 240,
        }
        active = [f for f, v in risk_factors.items() if v]

        print("\n🔍  Risk Factors:")
        if active:
            for f in active: print(f"    ⚠️  {f}")
        else:
            print("    ✓  None identified")

        # Recommendations
        print("\n📋  Recommendations:")
        if prediction == 1:
            for r in ["Consult a cardiologist", "Schedule a stress test",
                      "Monitor blood pressure daily", "Heart-healthy diet"]:
                print(f"    • {r}")
        else:
            for r in ["Annual check-ups", "Regular exercise",
                      "Monitor cholesterol", "Balanced diet"]:
                print(f"    • {r}")

        print("\n⚠️  AI tool only — always consult a healthcare professional.")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e} — Please check your inputs.")

# Run
if __name__ == "__main__":
    print("\n🎯 ML-based Heart Disease Risk Assessment (92% accuracy)")
    predict_patient()

    while True:
        again = input("\n🔄 Try another patient? (y/n): ").lower()
        if again == 'y':
            predict_patient()
        elif again == 'n':
            print("\n👋 Thank you! Remember to consult a doctor.")
            break
        else:
            print("Enter 'y' or 'n'.")