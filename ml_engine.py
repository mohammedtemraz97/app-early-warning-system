import os
import time
import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from scraper_features import clean_text, count_critical_keywords

# الميزات الخمس المعتمدة للتدريب والتنبؤ
FEATURE_COLS = ["review_length", "exclamation_count", "thumbs_up", "critical_keywords", "publish_hour"]


def _get_gemini_api_key(provided_key=None):
    """جلب مفتاح Gemini API من المعامل الممرر أو متغيرات البيئة أو Streamlit Secrets"""
    if provided_key and str(provided_key).strip():
        return str(provided_key).strip()
    env_key = os.environ.get("GEMINI_API_KEY")
    if env_key and str(env_key).strip():
        return str(env_key).strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass
    return None


def _call_gemini_with_fallback(api_key, prompt):
    """استدعاء Gemini مع اكتشاف النماذج المتاحة تلقائياً وإعادة المحاولة"""
    from google import genai
    client = genai.Client(api_key=api_key)

    candidate_models = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    try:
        for m in client.models.list():
            if "gemini" in m.name and "generateContent" in (m.supported_actions or []):
                clean_name = m.name.replace("models/", "")
                if clean_name not in candidate_models:
                    candidate_models.insert(0, clean_name)
    except Exception:
        pass

    last_error = "لم يتم العثور على استجابة من النموذج"
    for model_name in candidate_models[:5]:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                if response and response.text:
                    return response.text, None
            except Exception as e:
                last_error = str(e)
                if "404" in last_error or "API_KEY_INVALID" in last_error:
                    break
                time.sleep(1.5)

    return None, last_error


def train_and_evaluate_models(df):
    """تدريب ومقارنة نموذجي Random Forest و Logistic Regression وحفظ الأفضل"""
    X = df[FEATURE_COLS]
    y = df["is_critical"]

    # التحقق من وجود فئتين (1 و 0 كافيتين للتدريب)
    if y.nunique() < 2 or len(df) < 20:
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. تدريب نموذج الغابة العشوائية (Random Forest)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_f1 = f1_score(y_test, rf_preds, zero_division=0)

    # 2. تدريب نموذج الانحدار اللوجستي (Logistic Regression)
    lr_model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_f1 = f1_score(y_test, lr_preds, zero_division=0)

    # اختيار النموذج الأفضل بناءً على F1-Score
    if rf_f1 >= lr_f1:
        best_model = rf_model
        best_name = "Random Forest"
    else:
        best_model = lr_model
        best_name = "Logistic Regression"

    # استخراج أهمية الميزات من Random Forest لتفسير أسباب الأعطال
    importance_df = pd.DataFrame({
        "الميزة": ["طول المراجعة", "علامات التعجب (!)", "تأييد المستخدمين (👍)", "كلمات الأعطال الحرجة", "ساعة النشر"],
        "الأهمية (%)": (rf_model.feature_importances_ * 100).round(1)
    }).sort_values("الأهمية (%)", ascending=False)

    # حفظ النموذج الأفضل محلياً (Serialization)
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/warning_model.pkl")

    metrics_df = pd.DataFrame([
        {"النموذج": "Random Forest", "الدقة (Accuracy)": f"{rf_acc:.1%}", "معيار التوازن (F1-Score)": f"{rf_f1:.1%}"},
        {"النموذج": "Logistic Regression", "الدقة (Accuracy)": f"{lr_acc:.1%}", "معيار التوازن (F1-Score)": f"{lr_f1:.1%}"}
    ])

    return {
        "best_model": best_model,
        "best_name": best_name,
        "metrics_df": metrics_df,
        "importance_df": importance_df
    }


def predict_single_review(model, review_text, thumbs_up, publish_hour):
    """تنبؤ فوري لمراجعة جديدة بناءً على النموذج المدرّب"""
    cleaned = clean_text(review_text)
    features = pd.DataFrame([{
        "review_length": len(cleaned),
        "exclamation_count": str(review_text).count("!"),
        "thumbs_up": int(thumbs_up),
        "critical_keywords": count_critical_keywords(cleaned),
        "publish_hour": int(publish_hour)
    }])

    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1]
    return pred, prob, features.iloc[0].to_dict()


def generate_ai_action_plan(app_name, review_text, prob, extracted_feats):
    """توليد خطة استجابة فورية بواسطة Gemini AI مع خطة طوارئ محلية ذكية"""
    api_key = _get_gemini_api_key()

    if api_key:
        try:
            prompt = (
                f"أنت مهندس موثوقية أنظمة (SRE) ومدير منتج لتطبيق '{app_name}'. "
                f"وردت مراجعة مستخدم: '{review_text}' بنسبة خطورة عطل حرج تبلغ {prob:.1%}. "
                f"اكتب 3 خطوات تقنية عاجلة ومختصرة باللغة العربية لاحتواء المشكلة."
            )
            ai_text, _ = _call_gemini_with_fallback(api_key, prompt)
            if ai_text:
                return ai_text
        except Exception:
            pass

    # خطة الطوارئ المحلية (Offline Fallback) تعمل تلقائياً في حال تعذر الاتصال بالـ API
    actions = []
    if extracted_feats["critical_keywords"] >= 1:
        actions.append("- **فحص سجلات الأخطاء (Crash Logs):** مراجعة تقارير Firebase Crashlytics فوراً للكلمات المفتاحية المرصودة في التعليق.")
    if extracted_feats["thumbs_up"] >= 5:
        actions.append("- **رفع أولوية البلاغ (P1 Incident):** التعليق حظي بتأييد مرتفع، مما يشير إلى عطل عام يؤثر على شريحة واسعة من المستخدمين.")
    if extracted_feats["exclamation_count"] >= 2 or prob >= 0.7:
        actions.append("- **تواصل استباقي مع المستخدم:** إرسال رد رسمي سريع يوضح جاري العمل على التحديث الإصلاحي لتفادي هجرة المستخدمين للمنافسين.")
    if not actions:
        actions.append("- **مراقبة روتينية:** المراجعة ضمن النطاق الطبيعي؛ تُدرج ضمن التحسينات الدورية القادمة.")
    return "\n".join(actions)


def generate_app_level_plan(app_name, risk_rate, avg_prob, top_complaints, api_key=None):
    """توليد خطة استجابة هندسية شاملة للتطبيق ككل بناءً على تحليل جميع مراجعاته"""
    resolved_key = _get_gemini_api_key(api_key)

    if not resolved_key:
        return (
            f"### 🛠️ خطة الطوارئ المحلية لتطبيق ({app_name}):\n"
            f"*(ملاحظة: مفتاح `GEMINI_API_KEY` غير مضاف في Secrets الخاص بتطبيق Streamlit Cloud)*\n"
            f"1. **عزل التحديث الأخير:** مراجعة التغييرات البرمجية الأخيرة المرتبطة بأكثر الشكاوى تكراراً.\n"
            f"2. **فحص سجلات الأعطال (Crashlytics):** تتبع الأخطاء الحرجة في الخوادم وتطبيقات العملاء ذات الأولوية.\n"
            f"3. **إصدار تحديث عاجل (Hotfix):** معالجة الثغرات المكتشفة وإبلاغ المستخدمين المتضررين."
        )

    last_error = ""
    try:
        complaints_text = "\n- ".join(top_complaints[:5]) if top_complaints else "لا توجد نصوص شكاوى مفصلة"
        prompt = f"""
أنت مهندس موثوقية أنظمة (SRE) ومدير منتج خبير.
قم بتحليل الحالة الصحية الشاملة لتطبيق الموبايل التالي بناءً على مخرجات نموذج تعلم الآلة:
- اسم التطبيق: {app_name}
- نسبة المراجعات الحرجة في التطبيق: {risk_rate:.1f}%
- متوسط احتمالية الخطورة للتطبيق: {avg_prob:.1f}%
- عينة من أخطر شكاوى المستخدمين المكتشفة:
- {complaints_text}

المطلوب: قدّم تشخيصاً تنفيذياً موجزاً يذكر المشاكل الفعلية التي اشتكى منها المستخدمون، ثم خطة استجابة هندسية عاجلة من 3 خطوات عملية محددة لمعالجة مشاكل هذا التطبيق، باللغة العربية وبنقاط واضحة ومباشرة.
"""
        ai_text, err = _call_gemini_with_fallback(resolved_key, prompt)
        if ai_text:
            return ai_text
        last_error = err or "فشل توليد الرد"
    except Exception as e:
        last_error = str(e)

    return (
        f"### 🛠️ خطة الاستجابة الهندسية لتطبيق ({app_name}):\n"
        f"1. **تحليل السبب الجذري (RCA):** فحص الأخطاء المرتبطة بالشكاوى الأعلى خطورة.\n"
        f"2. **اختبار الأداء والاستقرار:** التحقق من استهلاك الذاكرة واستجابة الخوادم.\n"
        f"3. **نشر إصلاح سريع (Hotfix):** معالجة الأعطال الحرجة لوقف تراجع تقييم التطبيق.\n\n"
        f"*(تعذر الاتصال بـ Gemini API — السبب التقني: `{last_error}`)*"
    )