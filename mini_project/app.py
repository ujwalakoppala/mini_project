
import streamlit as st
import pandas as pd
import numpy as np
import json
import re
import io
from pathlib import Path
from groq import Groq

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Hotel Review AI | Complaint Extractor",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. CONSTANTS
# ============================================================

DEPARTMENTS = [
    "Housekeeping",
    "Front Desk",
    "Food",
    "Maintenance",
    "Billing"
]

SEVERITIES = ["Low", "Medium", "High"]

REQUIRED_COLUMNS = [
    "review_id",
    "hotel_branch",
    "stay_month",
    "rating",
    "review_text"
]

MODEL_NAME = "openai/gpt-oss-20b"

# ============================================================
# 3. CUSTOM CSS - MODERN DASHBOARD UI
# ============================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1120, #111c32);
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background: #101a2d;
    border-right: 1px solid #27364d;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -1px;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #f8fafc;
    margin-top: 20px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(145deg, #1e293b, #17243a);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #334155;
    min-height: 125px;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #ffffff;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.info-card {
    background: #18263d;
    border-left: 4px solid #38bdf8;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 12px;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
    font-size: 13px;
}

.stButton > button {
    background: linear-gradient(90deg, #2563eb, #06b6d4);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 18px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #0891b2);
    color: white;
    border: none;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🏨 Hotel Review Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered complaint extraction and department management system'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 5. SESSION STATE
# ============================================================

if "reviews" not in st.session_state:
    st.session_state.reviews = None

if "complaints" not in st.session_state:
    st.session_state.complaints = None

if "source_reviews" not in st.session_state:
    st.session_state.source_reviews = None

if "draft_response" not in st.session_state:
    st.session_state.draft_response = ""


# ============================================================
# 6. GROQ API CONFIGURATION
# ============================================================

def get_groq_client():

    try:
        api_key = st.secrets.get("GROQ_API_KEY")

        if not api_key:
            return None

        return Groq(api_key=api_key)

    except Exception:
        return None


# ============================================================
# 7. REMOVE PERSONAL INFORMATION
# ============================================================

def remove_personal_information(text):

    text = str(text)

    # Remove email addresses
    text = re.sub(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        '[EMAIL]',
        text
    )

    # Remove phone numbers
    text = re.sub(
        r'(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)',
        '[PHONE]',
        text
    )

    # Remove explicitly introduced guest names
    name_patterns = [
        r'(?i)\bmy name is\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}',
        r'(?i)\bguest name:\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}',
        r'(?i)\bguest:\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}'
    ]

    for pattern in name_patterns:
        text = re.sub(pattern, '[GUEST]', text)

    return text


# ============================================================
# 8. CSV VALIDATION
# ============================================================

def validate_dataframe(df):

    if df is None or df.empty:
        return False, "The uploaded CSV file is empty."

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        return False, (
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    if df["review_id"].isnull().any():
        return False, "Review IDs cannot be empty."

    if df["hotel_branch"].isnull().any():
        return False, "Hotel branch names cannot be empty."

    if df["stay_month"].isnull().any():
        return False, "Stay month cannot be empty."

    if df["rating"].isnull().any():
        return False, "Rating values cannot be empty."

    if df["review_text"].isnull().any():
        return False, "Review text cannot be empty."

    try:
        df["rating"] = pd.to_numeric(
            df["rating"],
            errors="raise"
        )
    except (ValueError, TypeError):
        return False, "Rating must contain numeric values."

    if not df["rating"].between(1, 5).all():
        return False, "Rating must be between 1 and 5."

    if not df["rating"].apply(
        lambda value: float(value).is_integer()
    ).all():
        return False, "Rating must be a whole number from 1 to 5."

    if df["review_text"].astype(str).str.strip().eq("").any():
        return False, "Review text cannot be empty."

    if df["review_id"].duplicated().any():
        return False, "Duplicate review IDs were found."

    return True, "CSV validation successful!"


# ============================================================
# 9. AI COMPLAINT EXTRACTION
# ============================================================

def extract_complaints(client, review):

    original_text = str(review["review_text"])

    safe_text = remove_personal_information(original_text)

    prompt = f"""
Analyze the following hotel review.

Extract every distinct complaint.

Return ONLY valid JSON in this format:

{{
    "complaints": [
        {{
            "issue": "Short description of complaint",
            "department": "Department name",
            "severity": "Low",
            "evidence": "Exact supporting phrase from review"
        }}
    ]
}}

RULES:

1. Allowed departments:
   Housekeeping, Front Desk, Food, Maintenance, Billing.

2. Severity must be Low, Medium or High.

3. Every complaint must have an evidence phrase.

4. The evidence phrase must be copied exactly
   from the supplied review text.

5. Never invent complaints.

6. One review can contain multiple complaints.

7. If there are no complaints, return:
   {{"complaints": []}}

8. Positive feedback is not a complaint.

9. Do not classify an issue into a department outside
   the fixed department list.

10. Return JSON only.

REVIEW:
{safe_text}
"""

    try:

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a hotel complaint extraction "
                        "assistant. Follow all instructions "
                        "and return valid JSON only."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_completion_tokens=1500
        )

        result = response.choices[0].message.content

        if not result:
            raise ValueError("Empty AI response.")

        result = result.strip()

        # Handle accidental Markdown code fences
        result = re.sub(
            r"^```(?:json)?\s*",
            "",
            result
        )

        result = re.sub(
            r"\s*```$",
            "",
            result
        )

        parsed = json.loads(result)

        if not isinstance(parsed, dict):
            raise ValueError("AI returned an invalid JSON object.")

        if "complaints" not in parsed:
            raise ValueError("Missing complaints field.")

        if not isinstance(parsed["complaints"], list):
            raise ValueError("Complaints must be a JSON list.")

        validated_complaints = []

        for item in parsed["complaints"]:

            if not isinstance(item, dict):
                continue

            issue = str(item.get("issue", "")).strip()
            department = str(
                item.get("department", "")
            ).strip()

            severity = str(
                item.get("severity", "")
            ).strip().capitalize()

            evidence = str(
                item.get("evidence", "")
            ).strip()

            # Validate required fields
            if not all([issue, department, severity, evidence]):
                continue

            # Validate department
            if department not in DEPARTMENTS:
                continue

            # Validate severity
            if severity not in SEVERITIES:
                continue

            # Evidence must exist in original review
            if evidence.casefold() not in original_text.casefold():
                continue

            validated_complaints.append({
                "review_id": review["review_id"],
                "hotel_branch": review["hotel_branch"],
                "stay_month": review["stay_month"],
                "rating": int(review["rating"]),
                "issue": issue,
                "department": department,
                "severity": severity,
                "evidence": evidence
            })

        return validated_complaints, None

    except json.JSONDecodeError:
        return [], "Invalid JSON received from AI."

    except Exception as error:
        return [], str(error)


# ============================================================
# 10. MANAGEMENT RESPONSE GENERATION
# ============================================================

def generate_management_response(client, review):

    safe_text = remove_personal_information(
        review["review_text"]
    )

    prompt = f"""
You are a professional hotel customer relations manager.

Write a polite and professional management response
to the following hotel review.

REVIEW:
{safe_text}

RULES:

1. Acknowledge the guest's experience.
2. Use professional and empathetic language.
3. Address the actual concerns mentioned.
4. Keep the response concise.
5. Do not admit legal liability.
6. Do not promise compensation, refunds or discounts.
7. Do not invent actions already completed.
8. Do not include personal guest information.

Return only the management response.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You write professional hotel management responses."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.4,
        max_completion_tokens=500
    )

    return response.choices[0].message.content.strip()


# ============================================================
# 11. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("# 🏨 Hotel AI")
st.sidebar.caption("Review Intelligence Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "📊 Dashboard",
        "📁 Upload Reviews",
        "🤖 AI Complaint Extraction",
        "🏢 Department Reports",
        "✉️ Management Response"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### ⚙️ System Information")
st.sidebar.caption("AI Engine: Groq API")
st.sidebar.caption("Model: " + MODEL_NAME)
st.sidebar.caption("Data Engine: Pandas")
st.sidebar.caption("UI: Streamlit")

client = get_groq_client()

if client is None:
    st.sidebar.error(
        "Groq API key not configured. "
        "Check .streamlit/secrets.toml."
    )


# ============================================================
# 12. UPLOAD REVIEWS PAGE
# ============================================================

if page == "📁 Upload Reviews":

    st.markdown(
        '<div class="section-title">📁 Upload Hotel Reviews</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload your hotel review dataset in CSV format."
    )

    uploaded_file = st.file_uploader(
        "Choose hotel_reviews.csv",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            valid, message = validate_dataframe(uploaded_df)

            if valid:

                st.session_state.reviews = uploaded_df.copy()
                st.session_state.complaints = None
                st.session_state.source_reviews = None
                st.session_state.draft_response = ""

                st.success(message)

                st.markdown("### Dataset Preview")

                st.dataframe(
                    uploaded_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.info(
                    f"Total reviews uploaded: {len(uploaded_df)}"
                )

            else:
                st.error(message)

        except Exception as error:
            st.error(f"Unable to read CSV: {error}")

    else:
        st.info(
            "Please upload a CSV file containing all five "
            "required columns."
        )

    # Load generated sample dataset
    st.divider()

    st.markdown("### Or use the generated sample dataset")

    sample_path = Path("data/hotel_reviews.csv")

    if sample_path.exists():

        if st.button("Load Sample Dataset"):

            try:

                sample_df = pd.read_csv(sample_path)

                valid, message = validate_dataframe(sample_df)

                if valid:

                    st.session_state.reviews = sample_df.copy()
                    st.session_state.complaints = None
                    st.session_state.source_reviews = None

                    st.success(
                        f"Sample dataset loaded! "
                        f"{len(sample_df)} reviews available."
                    )

                    st.dataframe(
                        sample_df.head(10),
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.error(message)

            except Exception as error:
                st.error(f"Sample loading error: {error}")

    else:
        st.warning(
            "Sample dataset not found. Run generate.py first."
        )


# ============================================================
# 13. DASHBOARD PAGE
# ============================================================

elif page == "📊 Dashboard":

    st.markdown(
        '<div class="section-title">📊 Analytics Dashboard</div>',
        unsafe_allow_html=True
    )

    df = st.session_state.reviews
    complaints = st.session_state.complaints

    if df is None:

        st.info(
            "Upload your hotel reviews or load the sample "
            "dataset to view the dashboard."
        )

    else:

        total_reviews = len(df)

        average_rating = df["rating"].mean()

        total_branches = df["hotel_branch"].nunique()

        total_complaints = (
            len(complaints)
            if complaints is not None
            else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        metrics = [
            (col1, "📝 Total Reviews", total_reviews),
            (col2, "⭐ Average Rating", f"{average_rating:.2f}/5"),
            (col3, "🏨 Hotel Branches", total_branches),
            (col4, "⚠️ Complaints", total_complaints)
        ]

        for column, label, value in metrics:

            with column:

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.markdown("### ⭐ Average Rating by Branch")

        branch_rating = (
            df.groupby("hotel_branch")["rating"]
            .mean()
            .reset_index()
        )

        st.bar_chart(
            branch_rating,
            x="hotel_branch",
            y="rating",
            color="#38bdf8"
        )

        st.markdown("### 📅 Average Rating by Month")

        month_rating = (
            df.groupby("stay_month")["rating"]
            .mean()
            .reset_index()
        )

        st.dataframe(
            month_rating.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### 📋 Recent Reviews")

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 14. AI COMPLAINT EXTRACTION PAGE
# ============================================================

elif page == "🤖 AI Complaint Extraction":

    st.markdown(
        '<div class="section-title">🤖 AI Complaint Extraction</div>',
        unsafe_allow_html=True
    )

    df = st.session_state.reviews

    if df is None:

        st.warning(
            "Upload or load a hotel review dataset first."
        )

    elif client is None:

        st.error(
            "Configure your Groq API key before extraction."
        )

    else:

        st.markdown(
            """
            <div class="info-card">
                AI will analyze each review, identify complaints,
                assign departments and verify supporting evidence.
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write(f"Reviews available: **{len(df)}**")

        if st.button(
            "🚀 Start AI Complaint Extraction",
            use_container_width=True
        ):

            all_complaints = []
            failed_reviews = []

            progress = st.progress(0)

            status = st.empty()

            total = len(df)

            for index, (_, review) in enumerate(df.iterrows()):

                status.write(
                    f"Analyzing review {index + 1} of {total}..."
                )

                results, error = extract_complaints(
                    client,
                    review
                )

                if error:

                    failed_reviews.append({
                        "review_id": review["review_id"],
                        "error": error
                    })

                else:
                    all_complaints.extend(results)

                progress.progress((index + 1) / total)

            st.session_state.complaints = pd.DataFrame(
                all_complaints,
                columns=[
                    "review_id",
                    "hotel_branch",
                    "stay_month",
                    "rating",
                    "issue",
                    "department",
                    "severity",
                    "evidence"
                ]
            )

            st.session_state.source_reviews = df.copy()

            st.session_state.failed_reviews = failed_reviews

            status.success("AI analysis completed!")

            st.rerun()

        if st.session_state.complaints is not None:

            results = st.session_state.complaints

            st.divider()

            st.markdown("### Extraction Results")

            st.metric(
                "Total Validated Complaints",
                len(results)
            )

            if results.empty:

                st.success(
                    "No validated complaints found. "
                    "Reviews may be positive or AI output "
                    "may have failed evidence validation."
                )

            else:

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

            failed = st.session_state.get(
                "failed_reviews",
                []
            )

            if failed:

                with st.expander(
                    f"⚠️ Failed reviews ({len(failed)})"
                ):

                    st.dataframe(
                        pd.DataFrame(failed),
                        use_container_width=True,
                        hide_index=True
                    )


# ============================================================
# 15. DEPARTMENT REPORTS PAGE
# ============================================================

elif page == "🏢 Department Reports":

    st.markdown(
        '<div class="section-title">🏢 Department-wise Reports</div>',
        unsafe_allow_html=True
    )

    complaints = st.session_state.complaints

    if complaints is None:

        st.warning(
            "Run AI complaint extraction before viewing reports."
        )

    elif complaints.empty:

        st.info("No validated complaints available.")

    else:

        st.markdown("### Department Summary")

        department_summary = (
            complaints.groupby("department")
            .agg(
                total_complaints=("issue", "count"),
                high=("severity", lambda x: (x == "High").sum()),
                medium=("severity", lambda x: (x == "Medium").sum()),
                low=("severity", lambda x: (x == "Low").sum())
            )
            .reindex(DEPARTMENTS, fill_value=0)
            .reset_index()
        )

        st.dataframe(
            department_summary,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### 📊 Complaint Counts")

        chart_data = department_summary[
            ["department", "total_complaints"]
        ]

        st.bar_chart(
            chart_data,
            x="department",
            y="total_complaints",
            color="#22d3ee"
        )

        st.markdown("### 🔍 Filter Complaints")

        selected_department = st.selectbox(
            "Select Department",
            ["All Departments"] + DEPARTMENTS
        )

        selected_severity = st.selectbox(
            "Select Severity",
            ["All Severities"] + SEVERITIES
        )

        filtered = complaints.copy()

        if selected_department != "All Departments":

            filtered = filtered[
                filtered["department"] == selected_department
            ]

        if selected_severity != "All Severities":

            filtered = filtered[
                filtered["severity"] == selected_severity
            ]

        st.write(
            f"Showing **{len(filtered)}** complaints."
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        # CSV EXPORT
        st.markdown("### 📥 Export Reports")

        csv_data = filtered.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Complaint Report CSV",
            data=csv_data,
            file_name="hotel_complaint_report.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# 16. MANAGEMENT RESPONSE PAGE
# ============================================================

elif page == "✉️ Management Response":

    st.markdown(
        '<div class="section-title">✉️ Management Response Generator</div>',
        unsafe_allow_html=True
    )

    df = st.session_state.reviews

    if df is None:

        st.warning("Upload hotel reviews first.")

    elif client is None:

        st.error("Groq API key is not configured.")

    else:

        st.write(
            "Select a review and generate a professional "
            "management response."
        )

        selected_id = st.selectbox(
            "Choose Review ID",
            df["review_id"].tolist()
        )

        selected_review = df[
            df["review_id"] == selected_id
        ].iloc[0]

        st.markdown("### Original Hotel Review")

        st.markdown(
            f"""
            <div class="info-card">
                <b>Review ID:</b> {selected_review['review_id']}<br>
                <b>Branch:</b> {selected_review['hotel_branch']}<br>
                <b>Rating:</b> {selected_review['rating']} / 5<br><br>
                {selected_review['review_text']}
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "✨ Generate Management Response",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Generating professional response..."
                ):

                    draft = generate_management_response(
                        client,
                        selected_review
                    )

                    st.session_state.draft_response = draft

                    st.success(
                        "Management response generated successfully!"
                    )

            except Exception as error:

                st.error(
                    f"Unable to generate response: {error}"
                )

        if st.session_state.draft_response:

            st.markdown("### 📝 Generated Response")

            st.text_area(
                "Review and edit the response",
                value=st.session_state.draft_response,
                height=180,
                key="management_response_editor"
            )

            st.caption(
                "Review the draft before sending it to a guest."
            )


# ============================================================
# 17. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        Hotel Review Complaint Extractor |
        Generative AI Mini Project AI-22<br>
        Built using Python • Streamlit • Pandas • Groq API
    </div>
    """,
    unsafe_allow_html=True
)
