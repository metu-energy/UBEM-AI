# tools/data_combiner.py

import pandas as pd
import logging

class DataCombiner:
    """
    An internal tool for combining DataFrames based on instructions from a plan.
    """
    def run(self, data_inputs: dict, instruction: str, params: dict) -> pd.DataFrame:
        """
        Main execution method.

        Args:
            data_inputs (dict): A dictionary of DataFrames from previous steps.
                                e.g., {'df1': pd.DataFrame, 'df2': pd.DataFrame}
            instruction (str): The operation to perform (e.g., "concatenate", "merge").
            params (dict): Parameters for the operation (e.g., 'on' key for merging).
        """
        if instruction == "concatenate":
            return self._concatenate(list(data_inputs.values()), params)
        elif instruction == "merge":
            dfs = list(data_inputs.values())
            if len(dfs) != 2:
                logging.error("Merge instruction requires exactly two DataFrames.")
                return pd.DataFrame()
            return self._merge(dfs[0], dfs[1], params)
        else:
            logging.warning(f"Unknown data_combiner instruction: {instruction}")
            return pd.DataFrame()

    def _concatenate(self, dfs: list[pd.DataFrame], params: dict) -> pd.DataFrame:
        """Concatenates a list of DataFrames."""
        # Add a source column to identify where the data came from
        for i, df in enumerate(dfs):
            df['source'] = params.get('source_labels', [])[i] or f"source_{i}"
        return pd.concat(dfs, ignore_index=True)

    def _merge(self, df1: pd.DataFrame, df2: pd.DataFrame, params: dict) -> pd.DataFrame:
        """Merges two DataFrames."""
        return pd.merge(df1, df2, **params)
    
if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    combiner = DataCombiner()
    
    df1 = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
    df2 = pd.DataFrame({'A': [5, 6], 'B': [7, 8]})
    
    combined_df = combiner.run(
        data_inputs={'df1': df1, 'df2': df2},
        instruction='concatenate',
        params={'source_labels': ['first', 'second']}
    )
    
    print(combined_df)

    # Example for merging
    df3 = pd.DataFrame({'A': [1, 2], 'C': [9, 10]})
    df4 = pd.DataFrame({'A': [1, 2], 'D': [11, 12]})
    merged_df = combiner.run(
        data_inputs={'df1': df3, 'df2': df4},
        instruction='merge',
        params={'on': 'A', 'how': 'inner'}
    )
    print(merged_df)