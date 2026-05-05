import streamlit as st

st.title("📧 Spam Email Detection")

user_input = st.text_area("Enter your message:")

if st.button("🚀 Check Message"):

    st.write("Button clicked ✅")

    import model

    result = model.predict_spam(user_input)

    st.write("Prediction done ✅")

    st.success(result)