import streamlit as st
from scraper_features import search_google_play, fetch_and_process_reviews
import plotly.express as px
from ml_engine import train_and_evaluate_models, predict_single_review, generate_ai_action_plan

# إعدادات الصفحة
st.set_page_config(page_title="نظام الإنذار المبكر للتطبيقات", page_icon="🚨", layout="wide")


# تهيئة ذاكرة الجلسة
if "search_results" not in st.session_state:
    st.session_state.search_results = {}
if "df_reviews" not in st.session_state:
    st.session_state.df_reviews = None
if "primary_app" not in st.session_state:
    st.session_state.primary_app = None
if "competitor_apps" not in st.session_state:
    st.session_state.competitor_apps = []
if "current_page" not in st.session_state:
    st.session_state.current_page = 1

# العنوان الرئيس للتطبيق
st.title("🚨 نظام الإنذار المبكر لتطبيقات الموبايل وتحليل المنافسين")
st.markdown("منصة ذكاء تنافسي حية لمراقبة مراجعات Google Play واكتشاف الأعطال الحرجة.")
st.divider()

# ==========================================
# المرحلة 1: البحث الديناميكي واختيار المنافسين
# ==========================================
st.header("1️⃣ البحث الديناميكي واختيار التطبيقات")
col_search, col_btn, col_reset = st.columns([3.5, 1, 0.8])

with col_search:
    search_query = st.text_input(
        "ابحث عن اسم التطبيق في Google Play (مثال: Talabat, Careem, Noon):",
        placeholder="اكتب اسم التطبيق هنا...",
        label_visibility="visible",
        key= "search_input_box"
    )

with col_btn:
    st.write("")
    st.write("")
    search_clicked = st.button("🔍 بحث في المتجر", use_container_width=True)

with col_reset:
    st.write("")
    st.write("")
    if st.button("🗑️ مسح الكل", use_container_width=True, help="مسح نتائج البحث والبيانات والرسوم لبدء تحليل جديد"):
        st.session_state.search_results = {}
        st.session_state.df_reviews = None
        st.session_state.primary_app = None
        st.session_state.competitor_apps = []
        st.session_state.current_page = 1
        if "search_input_box" in st.session_state:
            st.session_state.search_input_box = ""
        st.rerun()

if search_clicked and search_query.strip():
    with st.spinner("جاري البحث في المتجر..."):
        try:
            hits = search_google_play(search_query.strip())
            if hits:
                for app in hits:
                    label = f"{app['title']} ({app['appId']})"
                    st.session_state.search_results[label] = app
                st.success(f"تم العثور على {len(hits)} تطبيقات! يمكنك البحث عن كلمات أخرى لإضافة المزيد.")
            else:
                st.warning("لم يتم العثور على نتائج مطابقة.")
        except Exception as e:
            st.error(f"حدث خطأ أثناء البحث: {e}")

if st.session_state.search_results:
    available_apps = list(st.session_state.search_results.keys())
    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        primary_choice = st.selectbox("🎯 التطبيق الأساسي (تطبيق شركتك):", options=available_apps)

    with col2:
        competitor_options = [app for app in available_apps if app != primary_choice]
        competitor_choices = st.multiselect(
            "⚔️ التطبيقات المنافسة (اختر من 2 إلى 4):",
            options=competitor_options,
            max_selections=4
        )

    with col3:
        reviews_count = st.slider("📊 عدد المراجعات:", min_value=300, max_value=50, value=150, step=50)

    st.write("")
    if st.button("🚀 سحب المراجعات الحية وتجهيز البيانات", type="primary", use_container_width=True):
        if len(competitor_choices) < 2:
            st.warning("⚠️ يرجى اختيار تطبيقين منافسين على الأقل للمقارنة.")
        else:
            selected_apps = [(primary_choice, "التطبيق الأساسي")] + [(comp, "منافس") for comp in competitor_choices]
            with st.spinner("جاري سحب المراجعات الحية من Google Play وهندسة الميزات..."):
                try:
                    df_engineered = fetch_and_process_reviews(selected_apps, st.session_state.search_results, reviews_count)
                    if df_engineered is not None:
                        st.session_state.df_reviews = df_engineered
                        st.session_state.primary_app = st.session_state.search_results[primary_choice]["title"]
                        st.session_state.competitor_apps = [st.session_state.search_results[c]["title"] for c in competitor_choices]
                        st.session_state.current_page = 1
                        st.success(f"✅ تم سحب وهندسة {len(df_engineered)} مراجعة بنجاح!")
                    else:
                        st.error("لم يتم العثور على مراجعات كافية للتطبيقات المختارة.")
                except Exception as e:
                    st.error(f"حدث خطأ أثناء سحب المراجعات: {e}")

# ==========================================
# المرحلة 2: معاينة البيانات المهندسة
# ==========================================
if st.session_state.df_reviews is not None:
    st.divider()
    st.header("2️⃣ معاينة البيانات بعد هندسة الميزات الآلية")
    
    df = st.session_state.df_reviews
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("إجمالي المراجعات المسحوبة", len(df))
    col_m2.metric("عدد الشكاوى الحرجة (1-2 نجمة)", int(df["is_critical"].sum()))
    col_m3.metric("نسبة الخطر الإجمالية", f"{(df['is_critical'].mean() * 100):.1f}%")

    display_cols = ["app_name", "role", "score", "is_critical", "review_length", "exclamation_count", "thumbs_up", "critical_keywords", "publish_hour", "clean_content"]
    df_display = df[display_cols].copy()
    df_display.index = range(1, len(df_display) + 1)
    df_display.index.name = "#"

    items_per_page = 10
    total_pages = max(1, (len(df_display) - 1) // items_per_page + 1)
    if st.session_state.current_page > total_pages:
        st.session_state.current_page = 1

    start_idx = (st.session_state.current_page - 1) * items_per_page
    end_idx = min(start_idx + items_per_page, len(df_display))
    st.dataframe(df_display.iloc[start_idx:end_idx], use_container_width=True)

    # شريط التنقل المدمج بالأرقام أسفل الجدول في المنتصف
    curr = st.session_state.current_page
    pages_to_show = []
    for p in range(1, total_pages + 1):
        if p == 1 or p == total_pages or (curr - 1 <= p <= curr + 1):
            pages_to_show.append(p)
        elif pages_to_show[-1] != "...":
            pages_to_show.append("...")

    _, center_nav, _ = st.columns([2, 3, 2])
    with center_nav:
        nav_cols = st.columns(len(pages_to_show) + 2, gap="small")
        with nav_cols[0]:
            if st.button("◀", key="prev_pg", disabled=(curr == 1), use_container_width=True):
                st.session_state.current_page -= 1
                st.rerun()

        for idx, item in enumerate(pages_to_show):
            with nav_cols[idx + 1]:
                if item == "...":
                    st.markdown("<div style='text-align:center; padding-top:6px; color:gray;'>...</div>", unsafe_allow_html=True)
                else:
                    btn_type = "primary" if item == curr else "secondary"
                    if st.button(str(item), key=f"pg_{item}", type=btn_type, use_container_width=True):
                        st.session_state.current_page = item
                        st.rerun()

        with nav_cols[-1]:
            if st.button("▶", key="next_pg", disabled=(curr == total_pages), use_container_width=True):
                st.session_state.current_page += 1
                st.rerun()

        st.markdown(
            f"<div style='text-align:center; font-size:13px; color:#666; margin-top:-8px;'>"
            f"صفحة <b>{curr}</b> من <b>{total_pages}</b> • عرض <b>{start_idx + 1}-{end_idx}</b> من أصل <b>{len(df_display)}</b> مراجعة"
            f"</div>",
            unsafe_allow_html=True
        )

    st.write("")
    csv_data = df_display.to_csv(index=True).encode("utf-8-sig")
    st.download_button(
        label="📥 تحميل كامل البيانات المهندسة (CSV)",
        data=csv_data,
        file_name="engineered_reviews.csv",
        mime="text/csv",
        type="primary"
    )

    # ==========================================
    # المرحلة 4: التعلم الآلي ومحاكي الإنذار المبكر
    # ==========================================

    st.divider()
    st.header("4️⃣ محرك التعلم الآلي ومحاكي التنبؤ بالأعطال الحرجة")

    ml_results = train_and_evaluate_models(df)
    if ml_results is None:
        st.warning("⚠️ البيانات المسحوبة لا تحتوي على تنوع كافٍ بين التقييمات الإيجابية والحرجة لتدريب النموذج. جرّب سحب عدد أكبر من المراجعات.")
    else:
        col_m1, col_m2 = st.columns([1.2, 1])

        with col_m1:
            st.subheader("📊 مقارنة أداء النماذج (Evaluation)")
            st.dataframe(ml_results["metrics_df"], use_container_width= True, hide_index= True)
            st.success(f"🏆 النموذج المعتمد للتنبؤ الحي: **{ml_results['best_name']}** (تم حفظه في `models/warning_model.pkl`)")

        with col_m2:
            st.subheader("🔍 تفسير القرار (Feature Importance)")
            fig_imp = px.bar(
                ml_results["importance_df"],
                x="الأهمية (%)",
                y="الميزة",
                orientation="h",
                text="الأهمية (%)",
                color="الأهمية (%)",
                color_continuous_scale="Reds"
            )
            fig_imp.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_imp.update_layout(height=280, margin=dict(l=0, r=20, t=10, b=10), showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig_imp, use_container_width=True)


    #محاكي التنبؤ الذكي
    st.subheader("🔮 محاكي الإنذار المبكر الحي (اختبر أي تعليق جديد)")
    with st.form("live_warning_from"):
        f_col1, f_col2, f_col3 = st.columns([3,1,1])
        with f_col1:
            test_review = st.text_area(
                "نص مراجعة المستخدم الافتراضية:",
                    value="التطبيق يعلق ويفصل فجأة بعد التحديث الأخير!! مشكلة كبيرة في تسجيل الدخول",
                    height=100
            )
        with f_col2:
            test_thumbs = st.number_input("عدد الإعجابات (👍):", min_value=0, max_value=500, value=12)
        with f_col3:
            test_hour = st.slider("ساعة النشر (0-23):", min_value=0, max_value=23, value=21)

        predict_btn = st.form_submit_button("🚨 تحليل والتنبؤ بالخطورة", type="primary", use_container_width=True)

    if predict_btn and test_review.strip():
        pred, prob, feats = predict_single_review(ml_results["best_model"], test_review, test_thumbs, test_hour)
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            if pred == 1:
                st.error(f"🚨 **إنذار مبكر: شكوى حرجة محتملة!** (نسبة الخطورة: {prob:.1%})")
            else:
                st.success(f"✅ **مراجعة طبيعية / غير حرجة** (نسبة الخطورة: {prob:.1%})")
            st.caption(f"الميزات المستخرجة آلياً: الطول={feats['review_length']} | كلمات الأعطال={feats['critical_keywords']} | علامات التعجب={feats['exclamation_count']}")

        with res_col2:
            with st.spinner("🤖 جاري تحليل المشكلة وتوليد خطة الاستجابة عبر Gemini..."):
                advice = generate_ai_action_plan(st.session_state.primary_app, test_review, prob, feats)
            st.info(f"💡 **خطة الاستجابة المقترحة (AI Advisor):**\n\n{advice}")