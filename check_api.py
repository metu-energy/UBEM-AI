# check_api.py

from dotenv import load_dotenv 
from llm.llm_manager import llm_manager
from langchain_core.messages import HumanMessage
from langchain_core.exceptions import LangChainException

load_dotenv()

def check_gemini_api():
    """
    A simple script to verify that the Gemini API key is working correctly.
    """
    print("--- Starting Gemini API Check ---")

    try:
        # 2. Initialize the ChatGoogleGenerativeAI model via LLMManager
        model = llm_manager.get_default_llm()
        # 3. Send a simple test message
        print("Sending a test prompt to the Gemini API...")
        message = HumanMessage(content="In one short sentence, say hello and confirm you are working.")
        
        response = model.invoke([message])

        # 4. Print the result
        print("\n--- ✅ SUCCESS! ---")
        print("API Response:", response.content)

    except LangChainException as e:
        print("\n--- ❌ FAILURE! ---")
        print("An error occurred while trying to communicate with the API.")
        print("This often means the API key is invalid or has restrictions.")
        print("\nOriginal Error:", e)
    except Exception as e:
        print("\n--- ❌ FAILURE! ---")
        print("An unexpected error occurred.")
        print("\nOriginal Error:", e)

if __name__ == "__main__":
    check_gemini_api()