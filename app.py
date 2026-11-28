import streamlit as st
from scraper_features import search_google_play, fetch_and_process_reviews, resolve_app_input
import plotly.express as px
from ml_engine import train_and_evaluate_models, generate_app_level_plan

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
if "selected_competitors_list" not in st.session_state:
    st.session_state.selected_competitors_list = []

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
        "ابحث عن اسم التطبيق في Google Play أو الصق رابطه مباشرة:",
        placeholder="مثال: Talabat أو https://play.google.com/store/apps/details?id=...",
        label_visibility="visible",
        key="search_input_box"
    )

with col_btn:
    st.write("")
    st.write("")
    search_clicked = st.button("🔍 بحث / إضافة", use_container_width=True)

with col_reset:
    st.write("")
    st.write("")
    if st.button("🗑️ مسح الكل", use_container_width=True, help="مسح نتائج البحث والبيانات والرسوم لبدء تحليل جديد"):
        st.session_state.search_results = {}
        st.session_state.df_reviews = None
        st.session_state.primary_app = None
        st.session_state.competitor_apps = []
        st.session_state.selected_competitors_list = []
        st.session_state.current_page = 1
        if "search_input_box" in st.session_state:
            st.session_state.search_input_box = ""
        if "comp_live_search_box" in st.session_state:
            st.session_state.comp_live_search_box = ""
        st.rerun()

if search_clicked and search_query.strip():
    query_text = search_query.strip()
    with st.spinner("جاري البحث وجلب بيانات التطبيق من المتجر..."):
        try:
            # التحقق إذا كان المدخل رابط Google Play أو Package ID مباشر
            if "play.google.com" in query_text or ("." in query_text and " " not in query_text):
                resolved = resolve_app_input(query_text)
                if resolved:
                    app_obj = {
                        "title": resolved["title"],
                        "appId": resolved["app_id"],
                        "icon": resolved.get("icon", "")
                    }
                    label = f"{app_obj['title']} ({app_obj['appId']})"
                    st.session_state.search_results[label] = app_obj
                    st.success(f"✅ تمت إضافة التطبيق بنجاح: **{label}**")
                else:
                    st.warning("⚠️ تعذر العثور على التطبيق من الرابط المدخل، تأكد من صحة الرابط.")
            else:
                # البحث بالاسم في متجر Google Play
                hits = search_google_play(query_text)
                if hits:
                    for app in hits:
                        label = f"{app['title']} ({app['appId']})"
                        st.session_state.search_results[label] = app
                    st.success(f"تم العثور على {len(hits)} تطبيقات! يمكنك البحث عن كلمات أو روابط أخرى لإضافة المزيد.")
                else:
                    st.warning("لم يتم العثور على نتائج مطابقة.")
        except Exception as e:
            st.error(f"حدث خطأ أثناء البحث: {e}")

if st.session_state.search_results:
    available_apps = list(st.session_state.search_results.keys())
    col1, col2, col3 = st.columns([2, 2.5, 1])

    with col1:
        primary_choice = st.selectbox("🎯 التطبيق الأساسي (تطبيق شركتك):", options=available_apps)
        # إزالة التطبيق الأساسي من قائمة المنافسين المختارين إذا كان موجوداً
        st.session_state.selected_competitors_list = [
            c for c in st.session_state.selected_competitors_list if c != primary_choice and c in available_apps
        ]
        # عرض بطاقة التطبيق الأساسي مع أيقونته واسمه الكامل
        prim_info = st.session_state.search_results.get(primary_choice, {})
        with st.container(border=True):
            p_img, p_txt = st.columns([1, 4])
            with p_img:
                if prim_info.get("icon"):
                    st.image(prim_info["icon"], width=42)
                else:
                    st.markdown("🎯")
            with p_txt:
                st.markdown(f"**{prim_info.get('title', primary_choice)}**")
                st.caption(f"`{prim_info.get('appId', '')}`")

    with col2:
        competitor_options = [app for app in available_apps if app != primary_choice]
        competitor_choices = st.multiselect(
            "⚔️ التطبيقات المنافسة المختارة (من 2 إلى 4):",
            options=competitor_options,
            key="selected_competitors_list",
            max_selections=4
        )

        # عرض بطاقات واضحة بأسماء وأيقونات جميع المنافسين المختارين
        if st.session_state.selected_competitors_list:
            st.caption("📋 قائمة المنافسين المحددين حالياً:")
            grid_cols = st.columns(2)
            for idx, comp_label in enumerate(st.session_state.selected_competitors_list):
                app_info = st.session_state.search_results.get(comp_label, {})
                icon_url = app_info.get("icon", "")
                app_title = app_info.get("title", comp_label)
                app_pkg = app_info.get("appId", "")

                with grid_cols[idx % 2]:
                    with st.container(border=True):
                        c_img, c_txt, c_del = st.columns([1.2, 4, 1])
                        with c_img:
                            if icon_url:
                                st.image(icon_url, width=38)
                            else:
                                st.markdown("📱")
                        with c_txt:
                            st.markdown(f"**{app_title}**")
                            st.caption(f"`{app_pkg}`")
                        with c_del:
                            if st.button("✖", key=f"del_comp_{idx}", help="إزالة التطبيق"):
                                st.session_state.selected_competitors_list.remove(comp_label)
                                st.rerun()

        # مربع بحث فوري لاقتراح المنافسين (بالاسم أو رابط المتجر) وإضافتهم للأعلى
        comp_live_query = st.text_input(
            "🔎 اكتب بداية اسم التطبيق المنافس أو الصق رابطه واضغط Enter:",
            placeholder="مثال: PalPay أو https://play.google.com/store/apps/details?id=...",
            key="comp_live_search_box"
        )

        if comp_live_query.strip():
            query_c = comp_live_query.strip()
            if "play.google.com" in query_c or ("." in query_c and " " not in query_c):
                resolved_c = resolve_app_input(query_c)
                suggestions = (
                    [{"title": resolved_c["title"], "appId": resolved_c["app_id"], "icon": resolved_c.get("icon", "")}]
                    if resolved_c else []
                )
            else:
                suggestions = search_google_play(query_c)

            if suggestions:
                sug_map = {f"{s['title']} ({s['appId']})": s for s in suggestions if s.get("appId")}
                picked_suggestion = st.selectbox(
                    "👇 اختر التطبيق المطلوب من الاقتراحات لإضافته للمربع أعلاه:",
                    options=["-- اختر تطبيقاً من القائمة --"] + list(sug_map.keys()),
                    key="comp_suggestion_dropdown"
                )
                if picked_suggestion != "-- اختر تطبيقاً من القائمة --":
                    st.session_state.search_results[picked_suggestion] = sug_map[picked_suggestion]
                    if picked_suggestion != primary_choice and picked_suggestion not in st.session_state.selected_competitors_list:
                        if len(st.session_state.selected_competitors_list) < 4:
                            st.session_state.selected_competitors_list.append(picked_suggestion)
                            st.rerun()
                        else:
                            st.warning("⚠️ وصلت للحد الأقصى (4 تطبيقات منافسة).")
            else:
                st.info("💡 لم تظهر اقتراحات لهذا الاسم، جرّب كتابته بالإنجليزية (مثل PalPay) أو الصق رابط التطبيق من Google Play.")

    with col3:
        reviews_count = st.slider("📊 عدد المراجعات:", min_value=50, max_value=300, value=150, step=50)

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
                        
                        fetched_apps = set(df_engineered["app_name"].unique())
                        expected_apps = {st.session_state.search_results[lbl]["title"] for lbl, _ in selected_apps}
                        missing_apps = expected_apps - fetched_apps
                        
                        st.success(f"✅ تم سحب وهندسة {len(df_engineered)} مراجعة بنجاح!")
                        if missing_apps:
                            st.warning(f"⚠️ ملاحظة: التطبيقات التالية لم تتوفر لها مراجعات عامة على المتجر لذا لم تُدرج: {', '.join(missing_apps)}")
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
    # المرحلة 4: التعلم الآلي والتقييم الشامل للتطبيقات
    # ==========================================
    st.divider()
    st.header("4️⃣ محرك التعلم الآلي والتقييم الشامل للتطبيقات")

    ml_results = train_and_evaluate_models(df)
    if ml_results is None:
        st.warning("⚠️ البيانات المسحوبة لا تحتوي على تنوع كافٍ بين التقييمات الإيجابية والحرجة لتدريب النموذج. جرّب سحب عدد أكبر من المراجعات.")
    else:
        col_m1, col_m2 = st.columns([1.2, 1])

        with col_m1:
            st.subheader("📊 مقارنة أداء النماذج (Evaluation)")
            st.dataframe(ml_results["metrics_df"], use_container_width=True, hide_index=True)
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

        # التقييم الشامل ومؤشر الإنذار المبكر للتطبيقات
        st.divider()
        st.subheader("📊 التقييم الشامل ومؤشر الإنذار المبكر للتطبيقات")

        model = ml_results["best_model"]
        feature_cols = ["review_length", "exclamation_count", "thumbs_up", "critical_keywords", "publish_hour"]

        # اختيار التطبيق المراد تقييمه من التطبيقات المتاحة في البيانات المسحوبة
        available_apps_eval = df["app_name"].unique().tolist()
        selected_app = st.selectbox("اختر التطبيق لإجراء التقييم الشامل لمستوى الخطورة:", available_apps_eval)

        if st.button("تقييم صحة التطبيق وتوليد خطة الاستجابة 🚨", type="primary", use_container_width=True):
            app_df = df[df["app_name"] == selected_app].copy()

            # التنبؤ باحتمالية الخطورة لكل مراجعة في التطبيق
            X_app = app_df[feature_cols]
            probs = model.predict_proba(X_app)[:, 1] * 100
            preds = model.predict(X_app)

            app_df["risk_prob"] = probs
            app_df["predicted_critical"] = preds

            # حساب المؤشرات الكلية للتطبيق
            total_reviews = len(app_df)
            critical_count = int(preds.sum())
            risk_rate = (critical_count / total_reviews) * 100 if total_reviews > 0 else 0
            avg_prob = probs.mean() if total_reviews > 0 else 0

            # عرض بطاقات القياس الرئيسية للتطبيق
            col1, col2, col3 = st.columns(3)
            col1.metric("إجمالي المراجعات المحللة", f"{total_reviews} مراجعة")
            col2.metric("نسبة المراجعات الحرجة", f"{risk_rate:.1f}%", delta=f"{critical_count} شكوى حرجة", delta_color="inverse")
            col3.metric("مؤشر خطورة التطبيق العام", f"{avg_prob:.1f}%")

            # تحديد مستوى الإنذار العام للتطبيق
            if risk_rate >= 30 or avg_prob >= 50:
                st.error(f"🚨 إنذار أحمر: تطبيق ({selected_app}) يواجه موجة أعطال حرجة مرتفعة تتطلب تدخلاً هندسياً فورياً!")
            elif risk_rate >= 15 or avg_prob >= 30:
                st.warning(f"⚠️ تنبيه متوسط: تطبيق ({selected_app}) يُظهر مؤشرات عدم استقرار تستدعي المراقبة.")
            else:
                st.success(f"✅ وضع مستقر: تطبيق ({selected_app}) يعمل بكفاءة ومستوى الأعطال الحرجة ضمن الحدود الآمنة.")

            # استخراج أخطر 5 شكاوى في هذا التطبيق
            top_risky_df = app_df.sort_values(by="risk_prob", ascending=False).head(5)
            top_complaints = top_risky_df["content"].dropna().tolist()

            with st.expander("🔍 عرض أخطر 5 مراجعات أثّرت على تقييم التطبيق", expanded=True):
                for idx, row in top_risky_df.iterrows():
                    st.markdown(f"- **[خطورة {row['risk_prob']:.1f}% | 👍 {row['thumbs_up']}]**: {row['content']}")

            # توليد خطة الاستجابة الهندسية للتطبيق ككل عبر Gemini
            with st.spinner(f"جاري تحليل مشاكل تطبيق ({selected_app}) وتوليد خطة الإنقاذ عبر Gemini..."):
                api_key = st.secrets.get("GEMINI_API_KEY", "")
                plan = generate_app_level_plan(selected_app, risk_rate, avg_prob, top_complaints, api_key)
                st.info(plan)