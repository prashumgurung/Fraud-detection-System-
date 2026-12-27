import streamlit as st
import pandas as pd
import joblib 


model= joblib.load('Fraud_detection_pipeline.pkl')


st.title("Fraud Detection Prediction App ")

st.markdown("Please enter the transaction details and use the predict button")

st.divider()

transaction_type =st.selectbox("Transaction Type",["PAYMENT","TRANSFER","CASH_OUT","CASH_IN","DEBIT"])
amount=st.number_input("Amount",min_value=0.0,value=1000.0)

oldbalanceOrg=st.number_input("Old Balance (Sender )",min_value=0.0,value=10000.0)

newbalanceOrig=st.number_input("New Blance (Sender)", min_value=0.0,value=9000.0)


OldbalanceDest=st.number_input("Old Balance(Reciever)", min_value=0.0,value=0.0)

newbalanceDest=st.number_input("New Balance(Reciever)", min_value=0.0,value=0.0)



if st.button("Predict"):
    input_data=pd.DataFrame([{
        "type": transaction_type,
        "amount" : amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig":newbalanceOrig,
        "oldbalanceDest":OldbalanceDest,
        "newbalanceDest":newbalanceDest


    }])


    probability = model.predict_proba(input_data)[0, 1]
    prediction = int(probability >= 0.8)
    st.write(f"Fraud probability: {probability:.1%}")


    st.subheader(f"Prediction : '{int(prediction)}'")

    if prediction ==1:
        st.error("This transaction can be fraud")
    else:
        st.success('This transaction looks like it is not a Fraud')