import re
import pandas as pd
from google_play_scraper import search, reviews, Sort, app as gp_app

# قائمة كلمات الأعطال الحرجة (عربي + إنجليزي)
CRITICAL_WORDS = [
    "crash", "error", "freeze", "bug", "slow", "lag", "fail", "broken", "stuck", "update", "login", "worst",
    "مشكلة", "تعليق", "يعلق", "فاشل", "لا يعمل", "بطيء", "خطأ", "تحديث", "سيء", "زفت", "خراب", "تسجيل"
]

def search_google_play(query, lang="ar", country="sa", n_hits=10):
    """البحث عن التطبيقات في متجر Google Play مع معالجة أخطاء تغير هيكل المتجر وجلب الأيقونات"""
    results = []
    
    # 1. محاولة البحث بالإعدادات المطلوبة (عربي / السعودية)
    try:
        res = search(query, lang=lang, country=country, n_hits=n_hits)
        if isinstance(res, list):
            results.extend(res)
    except Exception:
        pass

    # 2. إذا فشل البحث الأول أو لم يُرجع نتائج، نجرب البحث باللغة الإنجليزية (us) كخطة بديلة تلقائية
    if not results:
        try:
            res_en = search(query, lang="en", country="us", n_hits=n_hits)
            if isinstance(res_en, list):
                results.extend(res_en)
        except Exception:
            pass

    valid_apps = []
    seen_ids = set()
    
    for item in results:
        if not isinstance(item, dict):
            continue
        app_id = item.get("appId")
        icon_url = item.get("icon", "")
        title = item.get("title", "")

        # إذا كان appId فارغاً (None)، نحاول جلبه تلقائياً عبر البحث باللغة الإنجليزية
        if not app_id and title:
            try:
                en_res = search(title, lang="en", country="us", n_hits=1)
                if isinstance(en_res, list) and en_res and isinstance(en_res[0], dict):
                    app_id = en_res[0].get("appId")
                    if not icon_url:
                        icon_url = en_res[0].get("icon", "")
            except Exception:
                pass

        if app_id and app_id not in seen_ids:
            seen_ids.add(app_id)
            valid_apps.append({
                "title": title if title else app_id,
                "appId": app_id,
                "icon": icon_url
            })

    return valid_apps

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
        app_id = app_info.get("appId")
        app_title = app_info.get("title", app_id)

        if not app_id:
            continue

        # محاولة السحب باللغة العربية أولاً
        try:
            result_reviews, _ = reviews(
                app_id,
                lang="ar",
                country="sa",
                sort=Sort.NEWEST,
                count=reviews_count
            )
        except Exception:
            result_reviews = []

        # التبديل للإنجليزية إذا كانت المراجعات العربية قليلة
        if len(result_reviews) < 10:
            try:
                result_reviews, _ = reviews(
                    app_id,
                    lang="en",
                    country="us",
                    sort=Sort.NEWEST,
                    count=reviews_count
                )
            except Exception:
                result_reviews = []

        for rev in result_reviews:
            rev["app_name"] = app_title
            rev["app_id"] = app_id
            rev["role"] = role
            all_reviews_list.append(rev)

    if not all_reviews_list:
        return None

    df_raw = pd.DataFrame(all_reviews_list)
    return engineer_features(df_raw)

def resolve_app_input(user_input):
    """
    تحويل مدخل المستخدم (رابط Google Play، أو Package ID، أو اسم تطبيق نصي)
    إلى قاموس يحتوي على (app_id, title, icon)
    """
    text = user_input.strip()
    if not text:
        return None

    # 1. التحقق إذا كان المدخل رابط Google Play يحتوي على id=...
    url_match = re.search(r"id=([a-zA-Z0-9._-]+)", text)
    if url_match:
        package_id = url_match.group(1)
        try:
            info = gp_app(package_id, lang="ar", country="sa")
            return {
                "app_id": package_id,
                "title": info.get("title", package_id),
                "icon": info.get("icon", "")
            }
        except Exception:
            return {"app_id": package_id, "title": package_id, "icon": ""}

    # 2. التحقق إذا كان المدخل Package ID مباشر (مثل com.whatsapp)
    if re.match(r"^[a-zA-Z0-9_]+(\.[a-zA-Z0-9_]+)+$", text):
        try:
            info = gp_app(text, lang="ar", country="sa")
            return {
                "app_id": text,
                "title": info.get("title", text),
                "icon": info.get("icon", "")
            }
        except Exception:
            return {"app_id": text, "title": text, "icon": ""}

    # 3. إذا كان اسماً نصياً عادياً (مثل: طلبات أو Careem)، نبحث عنه في المتجر ونأخذ أول نتيجة صالحة
    try:
        results = search_google_play(text, n_hits=1)
        if results:
            return {
                "app_id": results[0]["appId"],
                "title": results[0]["title"],
                "icon": results[0].get("icon", "")
            }
    except Exception:
        pass

    return None