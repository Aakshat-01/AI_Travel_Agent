from textwrap import dedent
from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.tools.serpapi import SerpApiTools
from agno.tools.duckduckgo import DuckDuckGoTools
import streamlit as st
import re
import os
from dotenv import load_dotenv
from agno.models.google import Gemini
from fpdf import FPDF
from datetime import datetime, timedelta

load_dotenv()


def generate_pdf_content(plan_text: str) -> bytes:
    """Generate a clean PDF from a travel itinerary text."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=11)
    
    clean_text = plan_text.encode('latin-1', 'replace').decode('latin-1')
    
    pdf.set_font("helvetica", 'B', 16)
    pdf.cell(0, 10, "Travel Itinerary Plan", new_x="LMARGIN", new_y="NEXT", align='C')
    pdf.ln(5)
    
    for line in clean_text.split('\n'):
        line_strip = line.strip()
        if not line_strip:
            pdf.ln(2)
            continue
        
        if line_strip.startswith('###'):
            pdf.set_font("helvetica", 'B', 12)
            pdf.multi_cell(0, 6, line_strip.replace('#', '').strip())
            pdf.ln(1)
        elif line_strip.startswith('##'):
            pdf.set_font("helvetica", 'B', 14)
            pdf.multi_cell(0, 7, line_strip.replace('#', '').strip())
            pdf.ln(2)
        elif line_strip.startswith('#'):
            pdf.set_font("helvetica", 'B', 16)
            pdf.multi_cell(0, 8, line_strip.replace('#', '').strip())
            pdf.ln(3)
        else:
            pdf.set_font("helvetica", size=10)
            display_line = line_strip.replace('**', '').replace('*', '')
            pdf.multi_cell(0, 5, display_line)
            pdf.ln(1)
            
    return bytes(pdf.output())


def safe_web_search(query: str) -> str:
    """Search the web for real-time travel information, attractions, hotels, and flight options.
    
    Args:
        query (str): The search query to look up.
        
    Returns:
        str: Search results or rate-limit warning.
    """
    try:
        from agno.tools.duckduckgo import DuckDuckGoTools
        tool = DuckDuckGoTools()
        return tool.web_search(query)
    except Exception as e:
        return f"Note: Web search tool is temporarily rate-limited or unavailable ({e}). Please construct the itinerary based on your extensive pre-trained knowledge about the destination."

st.set_page_config(page_title="AI Travel Planner")

st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}
    </style>
    """,
    unsafe_allow_html=True
)

st.title("AI Travel Planner", anchor=False)
st.caption("Plan your next adventure with AI Travel Planner by researching and planning a personalized itinerary on autopilot using Google Gemini")

if 'itinerary' not in st.session_state:
    st.session_state.itinerary = None

env_gemini_key = os.getenv("GOOGLE_API_KEY")
env_serp_key = os.getenv("SERP_API_KEY")

model = None
tools = []
valid_setup = False

gemini_api_key = env_gemini_key
if gemini_api_key:
    model = Gemini(id="gemini-3.1-flash-lite", api_key=gemini_api_key)
    valid_setup = True

if valid_setup:
    researcher = Agent(
        name="Researcher",
        role="Searches for travel destinations, activities, and accommodations based on user preferences",
        model=model,
        description=dedent(
            """\
        You are a world-class travel researcher. Given a travel destination and the number of days the user wants to travel for,
        search the web for the best travel activities and accommodations.
        """
        ),
        instructions=[
            "Given a travel destination and the number of days the user wants to travel for, first generate 1 highly relevant search query combining the destination and tourist highlights.",
            "Perform a web search using the provided search tool exactly once.",
            "From the results, extract and return the 10 most relevant recommendations.",
            "If the search tool is rate-limited or returns an error message, do not fail. Proceed and return what you can, using your pre-trained knowledge base.",
        ],
        tools=tools,
        add_datetime_to_context=True,
    )
    planner = Agent(
        name="Planner",
        role="Generates a draft itinerary based on user preferences and research results",
        model=model,
        description=dedent(
            """\
        You are a senior travel planner. Given a travel destination, the number of days the user wants to travel for, and a list of research results,
        your goal is to generate a draft itinerary that meets the user's needs and preferences.
        """
        ),
        instructions=[
            "Given a travel destination, the number of days the user wants to travel for, and a list of research results, generate a draft itinerary that includes suggested activities and accommodations.",
            "Ensure the itinerary is well-structured, informative, and engaging.",
            "Ensure you provide a nuanced and balanced itinerary, quoting facts where possible.",
            "Remember: the quality of the itinerary is important.",
            "Focus on clarity, coherence, and overall quality.",
            "Never make up facts or plagiarize. Always provide proper attribution.",
        ],
        add_datetime_to_context=True,
    )
    destination = st.text_input("Where do you want to go?")
    num_days = st.number_input("How many days do you want to travel for?", min_value=1, max_value=30, value=7)

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Generate Itinerary"):
            with st.spinner("Researching your destination..."):
                research_results: RunOutput = researcher.run(f"Research {destination} for a {num_days} day trip", stream=False)
                st.write(" Research completed")
                
            with st.spinner("Creating your personalized itinerary..."):
                prompt = f"""
                Destination: {destination}
                Duration: {num_days} days
                Research Results: {research_results.content}
                
                Please create a detailed itinerary based on this research.
                """
                response: RunOutput = planner.run(prompt, stream=False)
                st.session_state.itinerary = response.content
                st.write(response.content)
    
    with col2:
        if st.session_state.itinerary:
            pdf_content = generate_pdf_content(st.session_state.itinerary)
            
            st.download_button(
                label="Download Itinerary as PDF (.pdf)",
                data=pdf_content,
                file_name="travel_itinerary.pdf",
                mime="application/pdf"
            )