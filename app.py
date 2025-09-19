import streamlit as st
import docx
import spacy
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import io
import datetime
from config import USERS, ETHICAL_NOTE
import os

# Load models once (lightweight)
@st.cache_resource
def load_models():
    nlp = spacy.load("en_core_web_sm")
    model = SentenceTransformer('all-MiniLM-L6-v2')  # Tiny model, fast
    return nlp, model

nlp, embedder = load_models()

# Custom CSS injection
def inject_css():
    with open('styles.css') as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Theme switcher (top right)
def theme_switcher():
    if 'theme' not in st.session_state:
        st.session_state.theme = 'dark'
    
    col1, col2, col3 = st.columns([8, 1, 1])
    with col3:
        if st.button("🌙 Dark" if st.session_state.theme == 'light' else "☀️ Light", key="theme_btn"):
            st.session_state.theme = 'light' if st.session_state.theme == 'dark' else 'dark'
            st.rerun()
    
    theme_class = 'light-theme' if st.session_state.theme == 'light' else ''
    st.markdown(f'<div class="{theme_class} stApp"></div>', unsafe_allow_html=True)

# Footer with date/time
def footer():
    now = datetime.datetime(2025, 9, 19, 12, 0, 0)  # Hardcoded to Sep 19, 2025; change if needed
    st.markdown(f"""
    <div class="footer">
        © 2025 ResumeTailor | Last updated: {now.strftime('%B %d, %Y %H:%M:%S')}
    </div>
    """, unsafe_allow_html=True)

# Login Page (Hero with divs/boxes)
def login_page():
    st.markdown('<div class="box" style="text-align: center; max-width: 800px; margin: 0 auto;">', unsafe_allow_html=True)
    st.markdown("""
        <h1 class="hero-text">Land More Interviews, Faster</h1>
        <p style='font-size: 1.2em;'>Create a tailored resume for every job you apply to—in minutes</p>
        <div style='margin: 50px 0;'>
            <button class='btn-primary' onclick='this.style.display="none"; document.getElementById("login-form").style.display="block"'>Build Your Resume</button>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Mock floating resume div (like screenshot)
    col_left, col_mid, col_right = st.columns([1, 4, 1])
    with col_mid:
        st.markdown("""
            <div class="hero-div" style="background: rgba(255,255,255,0.1); padding: 20px; border-radius: 10px;">
                <div style="background: white; color: black; padding: 10px; border-radius: 5px; font-size: 12px;">
                    <strong>Sample Resume</strong><br>
                    John Doe<br>
                    Marketing Manager<br>
                    • Led campaigns... (excerpt)
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    # Login Box
    st.markdown('<div id="login-form" class="login-box box" style="display:none;">', unsafe_allow_html=True)
    st.markdown("<h3 style='color: #ff4500; text-align: center;'>Login / Sign Up</h3>", unsafe_allow_html=True)
    username = st.text_input("Username", key="user")
    password = st.text_input("Password", type="password", key="pass")
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("Login"):
            if username in USERS and USERS[username] == password:
                st.session_state['logged_in'] = True
                st.success("Logged in!")
                st.rerun()
            else:
                st.error("Wrong credentials. Demo: user/pass")
    with col_btn2:
        if st.button("Sign Up (Demo)"):
            st.info("Demo account created. Use user/pass.")
    st.markdown('</div>', unsafe_allow_html=True)

# Main App Page (Boxes for uploads/results)
def main_app():
    st.markdown('<div class="box">', unsafe_allow_html=True)
    st.markdown("<h2 style='color: #ff4500;'>Upload Your CV and JD</h2>", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Upload Boxes
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="box">', unsafe_allow_html=True)
        cv_file = st.file_uploader("Upload CV (.docx)", type="docx", key="cv")
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="box">', unsafe_allow_html=True)
        jd_file = st.file_uploader("Upload Job Description (.docx)", type="docx", key="jd")
        st.markdown('</div>', unsafe_allow_html=True)
    
    if cv_file and jd_file:
        # Read docs (same as before)
        def read_docx(file):
            doc = docx.Document(file)
            return '\n'.join([para.text for para in doc.paragraphs])
        
        cv_text = read_docx(cv_file)
        jd_text = read_docx(jd_file)
        
        # Extract skills (same)
        cv_doc = nlp(cv_text)
        jd_doc = nlp(jd_text)
        cv_skills = [chunk.text for chunk in cv_doc.noun_chunks if len(chunk.text) > 2]
        jd_skills = [chunk.text for chunk in jd_doc.noun_chunks if len(chunk.text) > 2]
        
        # Alignment score (same)
        cv_emb = embedder.encode(cv_skills)
        jd_emb = embedder.encode(jd_skills)
        sim_matrix = util.cos_sim(cv_emb, jd_emb)
        match_score = sim_matrix.max().item() * 100
        
        st.markdown('<div class="box">', unsafe_allow_html=True)
        st.metric("Match Score", f"{match_score:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Generate bullets (same)
        tailored_bullets = []
        for cv_skill in cv_skills[:5]:
            best_jd = max(jd_skills, key=lambda x: util.cos_sim(embedder.encode(cv_skill), embedder.encode(x)).item())
            tailored = f"- Leveraged {cv_skill.lower()} to achieve outcomes aligned with {best_jd.lower()} requirements."
            tailored_bullets.append(tailored)
        
        # Before/After Boxes
        st.markdown('<div class="box">', unsafe_allow_html=True)
        st.subheader("Before (Original CV Excerpt)")
        st.write(cv_text[:500] + "...")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="box">', unsafe_allow_html=True)
        st.subheader("After (Tailored Bullets)")
        for bullet in tailored_bullets:
            st.markdown(f"<span class='highlight'>{bullet}</span>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Score Sheet Columns as Boxes
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="box">', unsafe_allow_html=True)
            st.write("**CV Skills:**")
            for skill in cv_skills[:3]:
                st.write(f"• {skill}")
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="box">', unsafe_allow_html=True)
            st.write("**JD Skills:**")
            for skill in jd_skills[:3]:
                st.write(f"• {skill}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Export Box
        st.markdown('<div class="box">', unsafe_allow_html=True)
        if st.button("Export Tailored CV", key="export"):
            new_doc = docx.Document()
            new_doc.add_heading('Tailored CV', 0)
            for bullet in tailored_bullets:
                new_doc.add_paragraph(bullet)
            bio = io.BytesIO()
            new_doc.save(bio)
            bio.seek(0)
            st.download_button("Download DOCX", bio, "tailored_cv.docx")
        st.info(ETHICAL_NOTE)
        st.markdown('</div>', unsafe_allow_html=True)

# Trusted Companies (With Real Images in Box)
def trusted_section():
    st.markdown('<div class="logo-box">', unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; color: white; width: 100%;'>Trusted by employees at top companies</h3>", unsafe_allow_html=True)
    logos = [
        "https://seeklogo.com/images/A/adobe-logo-8E8E8E8E8E-seeklogo.com.png",  # Adobe
        "https://seeklogo.com/images/O/okta-logo-0B6E6E6E6E-seeklogo.com.png",  # Okta
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3d/Under_armour_logo.svg/302px-Under_armour_logo.svg.png",  # Under Armour
        "https://upload.wikimedia.org/wikipedia/commons/9/9a/EBay_logo.png",  # eBay
        "https://upload.wikimedia.org/wikipedia/commons/3/3d/Zapier_logo.png",  # Zapier
        "https://upload.wikimedia.org/wikipedia/commons/9/9a/LOOM-logo.png",  # Loom
        "https://upload.wikimedia.org/wikipedia/commons/5/5b/HashiCorp_Logo.png",  # HashiCorp
        "https://logo.svgcdn.com/l/tailwindcss.svg",  # Tailwind (SVG)
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a4/The_Logo_of_The_Washington_Post_Newspaper.svg/463px-The_Logo_of_The_Washington_Post_Newspaper.svg.png"  # Washington Post
    ]
    for logo_url in logos:
        st.markdown(f'<img src="{logo_url}" alt="Company Logo" />', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# FAQs (In Boxes)
def faqs():
    st.markdown('<div class="faq">', unsafe_allow_html=True)
    st.markdown("<h3 style='color: #ff4500;'>Frequently Asked Questions</h3>", unsafe_allow_html=True)
    
    questions = [
        ("What is an AI resume analyzer and how does it help with ATS?", "It scans your resume for keywords and structure to pass Applicant Tracking Systems (ATS) filters."),
        ("What does the match score mean?", "It's a percentage of how well your skills align with the job – higher means better fit!"),
        ("Can you generate recruiter emails and LinkedIn outreach?", "Yes, but this version focuses on resumes. Ask for an add-on!"),
        ("Do you send messages automatically?", "No, we don't automate outreach for ethical reasons."),
        ("How do I tailor my resume with Resume Tailor?", "Upload CV and JD, get tailored bullets instantly."),
        ("Who should tailor their resume?", "Anyone applying to jobs – especially career changers."),
        ("How is Resume Tailor different from keyword-only tools?", "We use semantic matching, not just keywords, for smarter alignments."),
        ("How much does it cost?", "Free for now! Premium features coming soon.")
    ]
    
    for q, a in questions:
        st.markdown(f"""
        <div class="faq-box">
            <details>
                <summary>{q}</summary>
                <p>{a}</p>
            </details>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# Run the App
def main():
    inject_css()
    theme_switcher()
    
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    
    st.title("ResumeTailor")  # Top nav-like, but simple
    
    if not st.session_state.logged_in:
        login_page()
    else:
        main_app()
    
    trusted_section()
    faqs()
    footer()

if __name__ == "__main__":
    main()