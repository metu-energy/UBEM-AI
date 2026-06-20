
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flask-server"))

from output_formatter import OutputFormatter

def test_markdown_rendering():
    formatter = OutputFormatter()
    
    # Test text with bold and newlines
    summary = "This is a **bold** statement.\nHere is a new line."
    
    result = formatter.generate_html_from_raw_prediction({
        'summary': summary,
        'baseline_df': None,
        'modified_df_list': []
    })
    
    print("Result HTML snippet:")
    print(result)
    
    if "<strong>bold</strong>" in result:
        print("✅ Bold text rendered correctly.")
    else:
        print("❌ Bold text NOT rendered correctly.")
        
    if "<br>" in result:
        print("✅ Newlines rendered correctly.")
    else:
        print("❌ Newlines NOT rendered correctly.")

if __name__ == "__main__":
    try:
        test_markdown_rendering()
    except Exception as e:
        print(f"Error: {e}")
