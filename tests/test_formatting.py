
import unittest
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from output_formatter import OutputFormatter

class TestFormatting(unittest.TestCase):
    def test_float_formatting(self):
        formatter = OutputFormatter()
        
        # Create a dataframe with float values
        df = pd.DataFrame({
            'A': [1.234567, 100.0, 0.009],
            'B': ['text', 'more text', 'end']
        })
        
        html_output = formatter.format_dataframe_with_teal_theme(df)
        
        print(html_output)
        
        # Check for 2 decimal places
        self.assertIn('1.23', html_output)
        self.assertNotIn('1.234567', html_output)
        
        # Check integer-like floats are also formatted (current logic formats all floats)
        self.assertIn('100.00', html_output)
        
        # Check rounding
        self.assertIn('0.01', html_output)

if __name__ == '__main__':
    unittest.main()
