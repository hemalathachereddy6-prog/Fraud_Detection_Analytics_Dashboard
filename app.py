import pandas as pd
import streamlit as st
import plotly.express as px

from data_preprocessing import clean_data, load_data
from model import train_model, predict_transactions

st.set_page_config(page_title='Fraud Detection Analytics Dashboard', layout='wide')
st.title('Fraud Detection Analytics Dashboard')
st.caption('Transaction analytics and machine-learning based fraud classification')

uploaded = st.sidebar.file_uploader('Upload transaction CSV', type=['csv'])

try:
    df = pd.read_csv(uploaded) if uploaded is not None else load_data('dataset.csv')
except Exception as exc:
    st.error(f'Unable to load dataset: {exc}')
    st.stop()

df = clean_data(df)

if 'Class' not in df.columns:
    st.error("The dataset must contain a 'Class' column where 0 = legitimate and 1 = fraud.")
    st.stop()

# Basic KPIs
fraud_count = int((df['Class'] == 1).sum())
legit_count = int((df['Class'] == 0).sum())
transactions = len(df)
total_amount = float(df['Amount'].sum()) if 'Amount' in df.columns else 0.0
fraud_pct = (fraud_count / transactions * 100) if transactions else 0.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric('Total Transactions', f'{transactions:,}')
c2.metric('Legitimate', f'{legit_count:,}')
c3.metric('Fraudulent', f'{fraud_count:,}')
c4.metric('Fraud %', f'{fraud_pct:.2f}%')
c5.metric('Total Amount', f'{total_amount:,.2f}')

st.subheader('Transaction Overview')
left, right = st.columns(2)
with left:
    counts = df['Class'].map({0: 'Legitimate', 1: 'Fraudulent'}).value_counts().reset_index()
    counts.columns = ['Status', 'Count']
    fig = px.bar(counts, x='Status', y='Count', title='Legitimate vs Fraudulent Transactions', text='Count')
    st.plotly_chart(fig, use_container_width=True)
with right:
    if 'Amount' in df.columns:
        fig2 = px.histogram(df, x='Amount', color=df['Class'].map({0:'Legitimate',1:'Fraudulent'}),
                            nbins=30, title='Transaction Amount Distribution')
        fig2.update_layout(legend_title_text='Status')
        st.plotly_chart(fig2, use_container_width=True)

st.subheader('Fraud Detection Model')
with st.spinner('Training Random Forest model...'):
    try:
        model, metrics, X_test, y_test, y_pred = train_model(df)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Accuracy', f"{metrics['accuracy']:.2%}")
        m2.metric('Precision', f"{metrics['precision']:.2%}")
        m3.metric('Recall', f"{metrics['recall']:.2%}")
        m4.metric('F1 Score', f"{metrics['f1_score']:.2%}")

        results = X_test.copy()
        results['Actual'] = y_test.values
        results['Predicted'] = y_pred
        st.dataframe(results.head(50), use_container_width=True)

        cm = metrics['confusion_matrix']
        cm_df = pd.DataFrame(cm, index=['Actual Legitimate', 'Actual Fraud'],
                             columns=['Predicted Legitimate', 'Predicted Fraud'])
        st.subheader('Confusion Matrix')
        st.dataframe(cm_df, use_container_width=True)

    except Exception as exc:
        st.warning(f'Model could not be trained on the current dataset: {exc}')

st.subheader('Transaction Data')
st.dataframe(df, use_container_width=True)

st.sidebar.markdown('### Filters')
status = st.sidebar.multiselect('Transaction Status', ['Legitimate', 'Fraudulent'], default=['Legitimate', 'Fraudulent'])
filtered = df[df['Class'].map({0:'Legitimate',1:'Fraudulent'}).isin(status)]
st.caption(f'Showing {len(filtered):,} filtered records')
st.dataframe(filtered, use_container_width=True)
