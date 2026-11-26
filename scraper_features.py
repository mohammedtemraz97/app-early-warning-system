import re
import pandas as pd
from google_play_scraper import search, reviews, Sort

# قائمة كلمات الأعطال الحرجة (عربي + إنجليزي)
CRITICAL_WORDS = [
    "crash", "error", "freeze", "bug", "slow", "lag", "fail", "broken", "stuck", "update", "login", "worst",
    "مشكلة", "تعليق", "يعلق", "فاشل", "لا يعمل", "بطيء", "خطأ", "تحديث", "سيء", "زفت", "خراب", "تسجيل"
]

def search_google_play(query, lang="ar", country="sa", n_hits=10):
    """البحث عن التطبيقات في متجر Google Play"""
    return search(query, lang=lang, country=country, n_hits=n_hits)

def clean_text(text):
    """تنظيف نص المراجعة من الروابط والمسافات الزائدة"""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def count_critical_keywords(text):
    """حساب عدد كلمات الأعطال الحرجة في النص"""
    text_lower = text.lower()
    return sum(1 for word in CRITICAL_WORDS if word in text_lower)

def engineer_features(df):
    """استخراج الميزات الرقمية الـ 5 وتحديد المتغير المستهدف"""
    df["clean_content"] = df["content"].apply(clean_text)
    df["review_length"] = df["clean_content"].apply(len)
    df["exclamation_count"] = df["content"].apply(lambda x: str(x).count("!"))
    df["thumbs_up"] = pd.to_numeric(df["thumbsUpCount"], errors="coerce").fillna(0).astype(int)
    df["critical_keywords"] = df["clean_content"].apply(count_critical_keywords)
    
    df["at"] = pd.to_datetime(df["at"], errors="coerce")
    df["publish_hour"] = df["at"].dt.hour.fillna(12).astype(int)
    
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(3)
    df["is_critical"] = (df["score"] <= 2).astype(int)
    return df

def fetch_and_process_reviews(selected_apps, search_results_dict, reviews_count):
    """سحب المراجعات الحية للتطبيقات المختارة وتطبيق هندسة الميزات عليها"""
    all_reviews_list = []
    
    for app_label, role in selected_apps:
        app_info = search_results_dict[app_label]
        app_id = app_info["appId"]
        app_title = app_info["title"]

        # محاولة السحب باللغة العربية أولاً
        result_reviews, _ = reviews(
            app_id,
            lang="ar",
            country="sa",
            sort=Sort.NEWEST,
            count=reviews_count
        )

        # التبديل للإنجليزية إذا كانت المراجعات العربية قليلة
        if len(result_reviews) < 10:
            result_reviews, _ = reviews(
                app_id,
                lang="en",
                country="us",
                sort=Sort.NEWEST,
                count=reviews_count
            )

        for rev in result_reviews:
            rev["app_name"] = app_title
            rev["app_id"] = app_id
            rev["role"] = role
            all_reviews_list.append(rev)

    if not all_reviews_list:
        return None

    df_raw = pd.DataFrame(all_reviews_list)
    return engineer_features(df_raw)