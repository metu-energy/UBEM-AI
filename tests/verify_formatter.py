import unittest
import pandas as pd
from output_formatter import OutputFormatter

class TestOutputFormatter(unittest.TestCase):
    def setUp(self):
        self.formatter = OutputFormatter()

    def test_format_titles(self):
        # Test Correlation Title
        html = self.formatter.format_standard_correlation_html({'pearson': {'significant_correlations': []}})
        self.assertIn('<h3 class="table-title">Correlation</h3>', html)
        
        # Test Prediction Titles with Valid Data
        df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
        raw_pred = {
            'summary': 'Test Summary', 
            'baseline_df': df, 
            'modified_df_list': [df]
        }
        html = self.formatter.generate_html_from_raw_prediction(raw_pred)
        
        # Check for "Prediction Summary"
        self.assertIn('<h3 class="table-title">Prediction Summary</h3>', html)
        
        # Check for "Retrofit scenario data"
        self.assertIn('Retrofit scenario data', html)
        
        # Test Explanation Format
        exp_html = self.formatter.format_explanation_html("Test Explanation")
        self.assertIn('<h3 class="table-title">🧠 Explanation</h3>', exp_html)
        self.assertIn('Test Explanation', exp_html)

if __name__ == '__main__':
    unittest.main()
