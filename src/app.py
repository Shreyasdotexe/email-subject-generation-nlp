# src/app.py

import streamlit as st
from src.inference import generate_subject_line

st.set_page_config(page_title="Email Subject Line Generator", layout="centered")

st.title(" Personalized Email Subject Line Generator")
st.markdown("Enter your email body below and get an AI-generated subject line.")

email_body = st.text_area(" Email Body", height=200, placeholder="Type your email content here...")

if st.button("Generate Subject Line"):
    if email_body.strip():
        subject = generate_subject_line(email_body)
        st.success(f" Suggested Subject Line:\n**{subject}**")
    else:
        st.warning("Please enter an email body to generate a subject line.")
