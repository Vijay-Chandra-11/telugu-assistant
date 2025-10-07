# ==============================================================================
# PDF/Image Smart Assistant with Telugu Translation
#
# This Streamlit application performs three main functions:
# 1. Extracts text from uploaded PDF and Image files using OCR.
# 2. Finds answers to questions (in English or Telugu) using a multilingual RoBERTa model.
# 3. Provides a two-way translator for English and Telugu.
# ==============================================================================

import streamlit as st
import fitz  # PyMuPDF
import easyocr
import numpy as np
from PIL import Image
from transformers import pipeline, AutoModelForSeq2SeqLM, NllbTokenizer

# --- Page Configuration ---
st.set_page_config(layout="wide")
st.title("📖 PDF/Image స్మార్ట్ అసిస్టెంట్ (Smart Assistant)")
st.markdown("మీ PDF లేదా ఇమేజ్‌ని అప్‌లోడ్ చేసి, ప్రశ్నలు అడగండి లేదా టెక్స్ట్ అనువదించండి.")

# --- MODEL LOADING (Cached for performance) ---
@st.cache_resource
def load_models():
    """Loads all necessary AI models."""
    # 1. OCR Reader for Telugu and English
    ocr_reader = easyocr.Reader(['te', 'en'])
    
    # 2. A powerful multilingual Question-Answering model that understands Telugu questions
    qa_pipeline = pipeline("question-answering", model="deepset/xlm-roberta-base-squad2")

    # 3. Your Custom English-to-Telugu Translation Model
    en_te_repo_id = "VijayChandra/english-to-telugu-translator-nllb"
    en_te_subfolder = "nllb_en_te_finetuned"
    
    en_te_tokenizer = NllbTokenizer.from_pretrained(
        en_te_repo_id, 
        subfolder=en_te_subfolder,
        src_lang="eng_Latn"
    )
    en_te_model = AutoModelForSeq2SeqLM.from_pretrained(
        en_te_repo_id,
        subfolder=en_te_subfolder
    )
    
    # 4. Telugu-to-English Translation Model (using the base NLLB model)
    te_en_repo_id = "facebook/nllb-200-distilled-600M"
    te_en_tokenizer = NllbTokenizer.from_pretrained(
        te_en_repo_id,
        src_lang="tel_Telu"
    )
    te_en_model = AutoModelForSeq2SeqLM.from_pretrained(te_en_repo_id)

    return ocr_reader, qa_pipeline, en_te_model, en_te_tokenizer, te_en_model, te_en_tokenizer

# --- CUSTOM TRANSLATION FUNCTIONS ---
def translate_en_to_te(text_to_translate, model, tokenizer):
    """Translates English to Telugu using the NLLB model."""
    inputs = tokenizer(text_to_translate, return_tensors="pt").to(model.device)
    translated_tokens = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.lang_code_to_id["tel_Telu"],
        max_length=1024
    )
    result = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
    return result

def translate_te_to_en(text_to_translate, model, tokenizer):
    """Translates Telugu to English using the NLLB model."""
    inputs = tokenizer(text_to_translate, return_tensors="pt").to(model.device)
    translated_tokens = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.lang_code_to_id["eng_Latn"],
        max_length=1024
    )
    result = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
    return result

# Load all models and handle potential errors
try:
    ocr_reader, qa_pipeline, en_te_model, en_te_tokenizer, te_en_model, te_en_tokenizer = load_models()
    st.success("అన్ని AI మోడల్స్ విజయవంతంగా లోడ్ చేయబడ్డాయి!")
except Exception as e:
    st.error(f"""
        మోడల్‌ను లోడ్ చేయడంలో లోపం ఏర్పడింది. దయచేసి తనిఖీ చేయండి:
        1. మీకు ఇంటర్నెట్ కనెక్షన్ ఉందని నిర్ధారించుకోండి.
        Error: {e}
    """)

# --- TEXT EXTRACTION LOGIC ---
def extract_text(file_bytes, file_type):
    """Extracts text from PDF or Image using a hybrid approach."""
    full_text = ""
    if file_type == 'pdf':
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            for page_num, page in enumerate(doc):
                text = page.get_text()
                if len(text.strip()) > 10:
                    full_text += text + "\n"
                else:
                    pix = page.get_pixmap()
                    img_bytes = pix.tobytes("png")
                    image_np = np.frombuffer(img_bytes, np.uint8)
                    img = Image.fromarray(image_np.reshape(pix.height, pix.width, pix.n))
                    ocr_results = ocr_reader.readtext(np.array(img))
                    page_text = " ".join([res[1] for res in ocr_results])
                    full_text += page_text + "\n"
            return full_text
        except Exception as e:
            return f"Error processing PDF: {e}"
    elif file_type in ['png', 'jpg', 'jpeg']:
        try:
            image_np = np.frombuffer(file_bytes, np.uint8)
            img = Image.open(Image.IO.BytesIO(image_np))
            ocr_results = ocr_reader.readtext(np.array(img))
            return " ".join([res[1] for res in ocr_results])
        except Exception as e:
            return f"Error processing Image: {e}"
    return ""

# --- UI AND LOGIC ---
uploaded_file = st.file_uploader("మీ PDF లేదా ఇమేజ్ ఫైల్‌ను ఇక్కడ అప్‌లోడ్ చేయండి", type=['pdf', 'png', 'jpg', 'jpeg'])

# Initialize session state for the translator
if 'translated_text' not in st.session_state:
    st.session_state.translated_text = ""

# Only proceed if models were loaded successfully
if 'en_te_model' in locals():
    # Create two columns for QA and the new Universal Translator
    col1, col2 = st.columns(2)

    with col1:
        st.header("1. పత్రాన్ని ప్రశ్నించండి")
        st.markdown("_(Question the Document)_")
        if uploaded_file:
            file_bytes = uploaded_file.getvalue()
            file_type = uploaded_file.type.split('/')[1]

            with st.spinner("ఫైల్ ప్రాసెస్ చేయబడుతోంది... OCR అవసరం కావచ్చు..."):
                context = extract_text(file_bytes, file_type)

            if context:
                st.session_state.context = context
                st.success("ఫైల్ విజయవంతంగా ప్రాసెస్ చేయబడింది!")
                
                question = st.text_input("పత్రం గురించి మీ ప్రశ్నను ఇక్కడ అడగండి (English or Telugu):")

                if st.button("సమాధానం కనుగొనండి"):
                    if question:
                        with st.spinner("AI సమాధానం కోసం వెతుకుతోంది..."):
                            qa_result = qa_pipeline(question=question, context=st.session_state.context)
                            english_answer = qa_result['answer']
                            
                            st.info(f"**Original Answer (English):** {english_answer}")

                            with st.spinner("ఆంగ్ల సమాధానాన్ని తెలుగులోకి అనువదిస్తోంది..."):
                                telugu_answer = translate_en_to_te(english_answer, en_te_model, en_te_tokenizer)
                                st.success(f"**Translated Answer (Telugu):** {telugu_answer}")
                    else:
                        st.warning("దయచేసి ఒక ప్రశ్నను అడగండి.")
                
                with st.expander("పత్రం నుండి సంగ్రహించిన పూర్తి టెక్స్ట్ చూడండి (View Full Extracted Text)"):
                    st.write(st.session_state.context)
            else:
                st.error("ఈ ఫైల్ నుండి టెక్స్ట్ సంగించడం సాధ్యం కాలేదు.")
        else:
            st.info("పత్రాన్ని ప్రశ్నించడానికి దయచేసి ఫైల్‌ను అప్‌లోడ్ చేయండి.")
    
    with col2:
        st.header("2. యూనివర్సల్ ట్రాన్స్‌లేటర్")
        st.markdown("_(Universal Translator)_")
        
        # Dropdowns for language selection
        source_lang = st.selectbox("Source Language", ["English", "Telugu"])
        target_lang = st.selectbox("Target Language", ["Telugu", "English"])
        
        # Input text area is now always editable
        input_text = st.text_area("Input Text", height=150, key="translator_input")
        
        if st.button("Translate", type="primary"):
            if input_text.strip():
                with st.spinner("Translating..."):
                    # Logic to choose the correct model and function
                    if source_lang == "English" and target_lang == "Telugu":
                        st.session_state.translated_text = translate_en_to_te(input_text, en_te_model, en_te_tokenizer)
                    elif source_lang == "Telugu" and target_lang == "English":
                        st.session_state.translated_text = translate_te_to_en(input_text, te_en_model, te_en_tokenizer)
                    else:
                        # Handle cases where source and target are the same
                        st.session_state.translated_text = input_text
            else:
                st.warning("Please enter text to translate.")
        
        # Output text area is always disabled and shows the result from session state
        st.text_area("Output Text", value=st.session_state.translated_text, height=150, disabled=True, key="translator_output")

