# classification_utils.py

import logging
from typing import Literal, Dict, Any
from transformers import pipeline
from sentence_transformers import CrossEncoder

# --- إعداد نظام التسجيل (Logging) ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s")

# --- تعريف نماذج التصنيف وإعادة الترتيب ---
CLASSIFIER_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
RERANK_MODEL = "BAAI/bge-reranker-base"

# --- متغيرات عالمية لحفظ النماذج بعد تحميلها ---
classifier = None
cross_encoder = None

def initialize_classifiers():
    global classifier, cross_encoder
    if classifier and cross_encoder:
        logging.info("نماذج التصنيف وإعادة الترتيب مهيأة بالفعل.")
        return
    try:
        logging.info(f"بدء تحميل مصنف النوايا: {CLASSIFIER_MODEL}")
        classifier = pipeline("zero-shot-classification", model=CLASSIFIER_MODEL, device=-1)
        logging.info("تم تحميل مصنف النوايا بنجاح.")
        logging.info(f"بدء تحميل نموذج إعادة الترتيب: {RERANK_MODEL}")
        cross_encoder = CrossEncoder(RERANK_MODEL)
        logging.info("تم تحميل نموذج إعادة الترتيب بنجاح.")
    except Exception as e:
        logging.critical(f"فشل حاسم أثناء تهيئة نماذج التصنيف: {e}", exc_info=True)
        raise

def classify_user_intent(question: str) -> Dict[str, Any]:
    # --- المرحلة 1: الفحص السريع باستخدام القواعد والكلمات المفتاحية ---
    question_lower = question.lower().strip()
    
    general_keywords = [
        "مرحبا", "السلام عليكم", "اهلا", "أهلا", "شكرا", "شكرًا", 
        "من انت", "من أنت", "ما هو اسمك", "ما اسمك", "كيف حالك"
    ]
    inappropriate_keywords = ["كلمة بذيئة", "إهانة", "سب"] # مثال: أضف كلمات حقيقية هنا

    # كلمات المتابعة التي يجب أن تصنف كفنية لتشغيل الذاكرة
    follow_up_keywords = ["اشرح", "وضح", "بالتفصيل", "باختصار", "لم افهم", "ماذا عن"]
    
    if any(keyword in question_lower for keyword in inappropriate_keywords):
        logging.info("قرار التوجيه (سريع): 'inappropriate' بناءً على الكلمات المفتاحية.")
        return {"decision": "inappropriate", "confidence": 1.0, "method": "keyword"}

    if any(keyword in question_lower for keyword in general_keywords):
        logging.info("قرار التوجيه (سريع): 'general' بناءً على الكلمات المفتاحية.")
        return {"decision": "general", "confidence": 1.0, "method": "keyword"}
        
    if any(keyword in question_lower for keyword in follow_up_keywords):
        logging.info("قرار التوجيه (سريع): 'technical' (سؤال متابعة) بناءً على الكلمات المفتاحية.")
        return {"decision": "technical", "confidence": 1.0, "method": "keyword"}

    # --- المرحلة 2: إذا لم تتطابق أي قاعدة، استخدم النموذج البطيء والدقيق ---
    logging.info("لم تتطابق القواعد السريعة، سيتم استخدام مصنف الذكاء الاصطناعي.")
    if not classifier:
        raise RuntimeError("مصنف النوايا غير مهيأ.")

    labels = [
        "سؤال تقني عن كيفية استخدام نظام أو برنامج أو حل مشكلة فنية",
        "سؤال عام، حوار، أو استفسار عن معلومات غير تقنية",
        "كلام غير مفهوم، عشوائي، أو بذيء"
    ]
    result = classifier(question, labels, multi_label=False)
    top_label = result['labels'][0]
    decision: Literal["technical", "general", "inappropriate"]
    
    if top_label == labels[0]: decision = "technical"
    elif top_label == labels[1]: decision = "general"
    else: decision = "inappropriate"
        
    logging.info(f"قرار التوجيه (نموذج): '{decision}' (بثقة: {result['scores'][0]:.2f})")
    return {"decision": decision, "confidence": result['scores'][0], "method": "model"}
