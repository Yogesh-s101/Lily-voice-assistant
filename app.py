import streamlit as st
import pandas as pd
import joblib
from distlib.compat import raw_input

model=joblib.load('svm_model.pkl')
scaler=joblib.load('scaler.pkl')
expected_columns=joblib.load('columns.pkl')

st.title("Heart stroke predction  by NOVA :)")
st.markdown("provide the following details")

age=st.slider("age",18,100,40)
sex=st.selectbox("SEX",['M','F'])
chest_pain=st.selectbox("chest pain type",['ATA','NAP','TA','ASY'])
resting_bp=st.number_input("resting blood pressure",80,200,120)
cholesterol=st.number_input("cholesterol pressure",100,600,200)
fasting_bs=st.selectbox("Fasting Blood Sugar > 120 mg/dl",[0,1])
resting_ecg=st.selectbox("Resting ECG",["Normal","ST","LVH"])
max_hr=st.slider("Maximum Heart Rate in mh/s",60,220,150)
exercise_angina=st.selectbox("Exercise-Induced Angina",["Y","N"])
oldpeak=st.slider("oldpeak (ST Depression)",0.0,6.0,1.0)
st_slope=st.selectbox("ST Slope",["Up","Flat","Down"])


if st.button("Predict"):
    raw_input={

        'Age':age,
        'Resting Blood Pressure':resting_bp,
        'Cholesterol':cholesterol,
        'Fasting Blood Sugar':fasting_bs,
        'Maximum Heart Rate':max_hr,
        'Oldpeak':oldpeak,
        'Sex_'+sex: 1,
        'ChestPainType_'+ chest_pain: 1,
        'RestingECG_' + resting_ecg:1,
        'ExerciseAngina' + exercise_angina:1,
        'ST_Slope_' + st_slope: 1,

    }
    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col]=0

    input_df=input_df[expected_columns]
    scaled_input=scaler.transform(input_df)
    prediction=model.predict(scaled_input)[0]

    if prediction == 1:
        st.error(" :C High Risk of Heart Disease")
    else:
        st.success(":D Low Risk Of Heart Disease")




