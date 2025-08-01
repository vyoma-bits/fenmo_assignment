import streamlit as st
import pandas as pd
import re
from typing import Optional
from config import GEMINI_API_KEY
from utils import find_employee, generate_offer_letter, create_pdf
from file_handler import validate_employee_data


def extract_employee_name_from_prompt(prompt: str) -> Optional[str]:
    match = re.search(r"for\s+([A-Za-z\s]+)", prompt, re.IGNORECASE)
    return match.group(1).strip() if match else None


def main():
    st.set_page_config(page_title="Offer Letter Generator", layout="centered")
    st.title(" Offer Letter Generator")

    st.write("Upload your employee CSV file and generate a personalized offer letter.")

    uploaded_file = st.file_uploader("Upload Employee CSV", type=['csv'])
    if uploaded_file:
        try:
            employee_data = pd.read_csv(uploaded_file)

            if not validate_employee_data(employee_data):
                st.error("CSV is missing required columns.")
                return

            st.success(f" Loaded {len(employee_data)} employee records.")
            employee_name = st.text_input("Enter Employee Name (e.g., John Smith)")

            if st.button("Generate Offer Letter"):
                if not employee_name:
                    st.warning("Please enter an employee name.")
                    return

                employee = find_employee(employee_data, employee_name)
                if not employee:
                    st.error(f" Employee '{employee_name}' not found in CSV.")
                    return

                with st.spinner("Generating offer letter..."):
                    letter, _, _ = generate_offer_letter(employee, GEMINI_API_KEY)

                if "Error" in letter:
                    st.error(letter)
                else:
                    st.markdown("###  Offer Letter")
                    st.markdown(letter)

                    pdf_buffer = create_pdf(letter, f"offer_letter_{employee_name.replace(' ', '_')}.pdf")
                    st.download_button(
                        label=" Download as PDF",
                        data=pdf_buffer,
                        file_name=f"offer_letter_{employee_name.replace(' ', '_')}.pdf",
                        mime="application/pdf"
                    )

        except Exception as e:
            st.error(f"Failed to process file: {e}")


if __name__ == "__main__":
    main()
