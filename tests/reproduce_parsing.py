
import unittest
import ast
import json
import re

class TestContextParsing(unittest.TestCase):
    def test_parsing_stringified_messages(self):
        # Data from user log
        messages = [
            "content='You are an advanced agent...' id='1'",
            "content=\"{'method': 'iqr', 'outliers_detected': {'2050_iod': {'outlier_ids': ['3_6', '7_18']}}}\" name='detect_outliers' id='2'",
            "content=\"{'method': 'iqr', \n'outliers_detected': {'2050_iod': {'outlier_ids': ['multiline_id']}}}\" name='detect_outliers_multi' id='3'"
        ]
        
        outlier_ids = []
        
        print(f"DEBUG: Processing {len(messages)} messages")
        
        for msg in messages:
            content = None
            tool_name = None
            
            # Existing logic
            if hasattr(msg, 'content'):
                content = msg.content
                tool_name = getattr(msg, 'name', 'unknown')
            elif isinstance(msg, dict):
                content = msg.get('content')
                tool_name = msg.get('name', 'unknown')
            
            # THE MISSING LOGIC (Simulating what I need to add)
            elif isinstance(msg, str):
                # Try to extract content='...' or content="..."
                import re
                # Updated regex with DOTALL
                match = re.search(r"content=(['\"])(.*?)\1", msg, re.DOTALL)
                if match:
                    content = match.group(2)
                    # Also try to extract name
                    name_match = re.search(r"name=(['\"])(.*?)\1", msg)
                    if name_match:
                        tool_name = name_match.group(2)
            
            print(f"DEBUG: Extracted content: {content[:50] if content else 'None'}")
            
            if content:
                # Existing parsing logic
                parsed_content = None
                try:
                    parsed_content = json.loads(content)
                except:
                    try:
                        if content.strip().startswith('{') and content.strip().endswith('}'):
                            parsed_content = ast.literal_eval(content)
                    except Exception as e:
                        print(f"DEBUG: ast eval failed: {e}")
                        pass
                
                if parsed_content and isinstance(parsed_content, dict):
                    if 'outliers_detected' in parsed_content:
                        details = parsed_content['outliers_detected'].get('2050_iod', {})
                        if 'outlier_ids' in details:
                            ids = details['outlier_ids']
                            print(f"DEBUG: Found IDs: {ids}")
                            outlier_ids.extend(ids)

        self.assertIn('3_6', outlier_ids)
        self.assertIn('7_18', outlier_ids)
        self.assertIn('multiline_id', outlier_ids)

if __name__ == '__main__':
    unittest.main()
