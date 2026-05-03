import streamlit as st
import pickle
import numpy as np

model2=pickle.load(open("titanic.pkl","rb"))

st.title("Titanic Survival Predictor")

age=int(st.number_input("Age"))
fare=int(st.number_input("Fare"))
sibsp=int(st.number_input("SibSp"))
parch=int(st.number_input("Parch"))
family_size=int(st.number_input("family_size"))

sex_male=st.selectbox("Sex",["male","female"])
pclass=st.selectbox("Pclass",[1,2,3])
family_type=st.selectbox("family type",["Alone","Medium","Large"])
embarked=st.selectbox("Embarked",["S","Q","C"])
#encoding

sex_male=1 if sex_male=="male" else 0
pclass_2=1 if pclass==2 else 0
pclass_3=1 if pclass==3 else 0
embarked_Q=1 if embarked == "Q" else 0
embarked_S=1 if embarked == "S" else 0

if family_type =="Alone":
    family_type_Large=0
    family_type_Medium=0
elif family_size=="Medium":
    family_type_Large=0
    family_type_Medium=1
else:
    family_type_Medium=0
    family_type_Large=1        


input_data=np.array([[age,sibsp,parch,fare,sex_male,pclass_2,pclass_3,family_size,family_type_Large,family_type_Medium,embarked_Q,embarked_S]])

if st.button("Predict"):
    result=model2.predict(input_data)
    if result[0]==1:
        st.success("Survived")
    else:
        st.error("Did not survive")    