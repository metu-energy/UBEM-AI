# app.py - Updated to use the complete hybrid orchestrator

import logging
import json
import uuid
from flask import Flask, request, jsonify, session, render_template, Response
from flask_session import Session
from plotly.graph_objects import Figure
import plotly.io as pio
from dotenv import load_dotenv
import numpy as np
import pandas as pd
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots
    
# Import intelligent orchestrator as primary
from intelligent_orchestrator import IntelligentOrchestrator  # Main orchestrator with LLM reasoning
from tools.database_manager import DatabaseManager
from reasoning_stream_manager import reasoning_stream_manager
from llm.llm_manager import llm_manager

load_dotenv()

# --- Basic Flask App Setup ---
app = Flask(__name__)
app.config["SECRET_KEY"] = "a-good-secret-key-is-important"
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "filesystem"
Session(app)

logging.basicConfig(level=logging.INFO)

def safe_convert_numpy(obj):
    """
    Recursively convert NumPy types to Python native types for JSON serialization.
    Handles NaN/Infinity values by converting them to None.
    """
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        # Handle NaN and Infinity
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return [safe_convert_numpy(x) for x in obj.tolist()]
    # Handle pandas objects explicitly
    elif isinstance(obj, (pd.Series, pd.Index)):
        return [safe_convert_numpy(x) for x in obj.tolist()]
    elif isinstance(obj, dict):
        return {k: safe_convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [safe_convert_numpy(x) for x in obj]
    elif isinstance(obj, tuple):
        return [safe_convert_numpy(x) for x in obj]
    # Check for scalar pandas NA values (not arrays/lists/tuples/dicts)
    # We wrap this in try-except because complex objects might still cause truthiness errors in pd.isna()
    try:
        if not isinstance(obj, (np.ndarray, list, tuple, dict)) and pd.isna(obj):
            return None
    except (ValueError, TypeError):
        # If pd.isna(obj) returns an array or raises an error, it's not a scalar NA
        pass
    
    # The original function had a more general numpy object handler and a final else.
    # This new structure covers common numpy types. For anything else, return as is.
    if isinstance(obj, np.datetime64): # Keep specific datetime handling if needed
        return str(obj)
    elif hasattr(obj, 'dtype'):  # Any other numpy object not explicitly handled above
        try:
            return obj.item() if hasattr(obj, 'item') else obj.tolist()
        except (ValueError, AttributeError):
            return str(obj)
    else:
        return obj


def convert_plotly_figure_to_json(fig):
    """Convert a Plotly figure to a JSON-safe dictionary."""
    print(f"🔄 CONVERT PLOTLY: Converting figure type: {type(fig)}")
    try:
        if isinstance(fig, dict):
            figure_dict = fig
            print(f"✅ CONVERT PLOTLY: Figure is already a dict")
        else:
            figure_dict = fig.to_dict()
            print(f"✅ CONVERT PLOTLY: Successfully converted to dict")
        print(f"🔍 CONVERT PLOTLY: Number of traces: {len(figure_dict.get('data', []))}")
        print(f"🔍 CONVERT PLOTLY: Layout keys: {list(figure_dict.get('layout', {}).keys())}")
        
        # Debug first trace
        if figure_dict.get('data'):
            first_trace = figure_dict['data'][0]
            print(f"🔍 CONVERT PLOTLY: First trace type: {first_trace.get('type')}")
            print(f"🔍 CONVERT PLOTLY: First trace keys: {list(first_trace.keys())}")

        
        # CRITICAL FIX: Iterate over figure_dict data, not fig object
        # This handles both Figure objects (converted to dict) and raw dicts
        traces = figure_dict.get('data', [])
        for i, trace_obj in enumerate(traces):
            data_attrs = [
                'x', 'y', 'z', 'values', 'labels', 'parents', 'ids',
                'lat', 'lon', 'locations', 'open', 'high', 'low', 'close',
                'a', 'b', 'c', 'u', 'v', 'intensity', 'dimensions',
                'cells', 'header', 'source', 'target', 'value',
                'theta', 'r', 'text', 'hovertext', 'customdata',
                'error_x', 'error_y', 'xaxis', 'yaxis', 'zaxis'
            ]
            
            for attr in data_attrs:
                # Handle both dict and object access
                if isinstance(trace_obj, dict):
                    attr_value = trace_obj.get(attr)
                else:
                    attr_value = getattr(trace_obj, attr, None)

                if attr_value is not None:
                    # Check for None explicitly to avoid "truth value of array" error
                    try:
                        if hasattr(attr_value, 'tolist'):
                            figure_dict['data'][i][attr] = attr_value.tolist()
                        elif isinstance(attr_value, (list, tuple)):
                            figure_dict['data'][i][attr] = safe_convert_numpy(attr_value)
                        elif hasattr(attr_value, '__iter__') and not isinstance(attr_value, str):
                            figure_dict['data'][i][attr] = list(attr_value)
                    except (AttributeError, TypeError, ValueError):
                        pass
            
            # Special handling for nested data structures
            try:
                # Cells in table
                if 'cells' in figure_dict['data'][i] and 'values' in figure_dict['data'][i]['cells']:
                     figure_dict['data'][i]['cells']['values'] = safe_convert_numpy(figure_dict['data'][i]['cells']['values'])
            except (AttributeError, TypeError, ValueError, KeyError):
                pass
            
            try:
                # Header in table
                if 'header' in figure_dict['data'][i] and 'values' in figure_dict['data'][i]['header']:
                     figure_dict['data'][i]['header']['values'] = safe_convert_numpy(figure_dict['data'][i]['header']['values'])
            except (AttributeError, TypeError, ValueError, KeyError):
                pass
        
        figure_dict = safe_convert_numpy(figure_dict)
        return figure_dict
        
    except Exception as e:
        import traceback
        logging.error(f"Error converting Plotly figure to JSON: {e}")
        logging.error(traceback.format_exc())
        return {
            "data": [{"x": [0, 1], "y": [0, 0], "type": "scatter", "mode": "lines", "name": "Error"}],
            "layout": {"title": f"Visualization Error: {str(e)}"}
        }

# --- One-time Application Initialization ---
# LLM initialized via LLMManager


BASELINE_DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME"),
    "db_type": os.getenv("DB_TYPE")
}
DB_MANAGER = DatabaseManager(baseline_db_config=BASELINE_DB_CONFIG)

# Smart orchestrator instances (primary)
orchestrator_instances = {}

# --- Web Routes ---

@app.route('/')
def index():
    """Serves the main chat page."""
    return render_template('index.html')

@app.route('/set_model', methods=['POST'])
def set_model():
    """Update the default LLM for the application and current session."""
    model_name = request.json.get('model_name')
    
    if not model_name:
        return jsonify({"error": "No model name provided"}), 400
        
    try:
        # 1. Update the global default in the LLM manager
        llm_manager.set_default_model(model_name)
        
        # 2. Update the current active session's orchestrator if it exists
        session_id = session.get('session_id')
        if session_id and session_id in orchestrator_instances:
            # Swap the LLM on the fly without breaking memory
            orchestrator_instances[session_id].llm = llm_manager.get_default_llm()
            print(f"🔄 Switched session {session_id} to {model_name}")
            
        return jsonify({"success": True, "message": f"Model switched to {model_name}"})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logging.error(f"Error setting model: {e}")
        return jsonify({"error": "Failed to switch model"}), 500

@app.route('/chat', methods=['POST'])
def handle_chat():
    """Main chat handler using smart orchestrator."""
    user_prompt = request.json.get('prompt')
    is_clarification_response = request.json.get('is_clarification_response', False)
    original_query = request.json.get('original_query', '')
    clarification_context = request.json.get('clarification_context', {})
    
    if not user_prompt:
        return jsonify({"error": "Prompt is required"}), 400

    # Generate or get session ID
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
        print(f"🤖 SMART CHAT: Created NEW session ID: {session['session_id']}")
    else:
        print(f"🤖 SMART CHAT: Using EXISTING session ID: {session['session_id']}")
    
    session_id = session['session_id']

    # Create intelligent orchestrator instance if needed
    if session_id not in orchestrator_instances:
        logging.info(f"New intelligent session ({session_id}). Creating IntelligentOrchestrator.")
        try:
            orchestrator_instances[session_id] = IntelligentOrchestrator(
                llm=llm_manager.get_default_llm(), 
                db_manager=DB_MANAGER
            )
            print(f"🧠 INTELLIGENT CHAT: Created NEW intelligent orchestrator for session {session_id}")
        except Exception as e:
            logging.error(f"Failed to create IntelligentOrchestrator for session {session_id}: {e}")
            return jsonify({"response": {"type": "error", "data": "Could not initialize intelligent session."}}), 500
    else:
        print(f"🧠 INTELLIGENT CHAT: Using EXISTING intelligent orchestrator for session {session_id}")

    orchestrator = orchestrator_instances[session_id]

    try:
        if is_clarification_response and original_query and clarification_context:
            # Handle clarification response with new system
            print(f"🤝 CLARIFICATION RESPONSE: '{user_prompt}' for original query: '{original_query}'")
            # Parse clarifications from the response - handle both dict and string contexts
            if isinstance(clarification_context, dict):
                clarifications = {clarification_context.get("question", "clarification"): user_prompt}
            else:
                # If it's a string, use it as the question key
                clarifications = {str(clarification_context): user_prompt}
            result = orchestrator.process_query(original_query, clarifications=clarifications, session_id=session_id)
        else:
            # Handle new query with intelligent orchestrator
            print(f"🚀 NEW QUERY: '{user_prompt}'")
            result = orchestrator.process_query(user_prompt, session_id=session_id)
        
        data = result.get('data')
        has_data = "Yes" if data is not None and (not hasattr(data, 'empty') or not data.empty) else "No"
        print(f"🤖 INTELLIGENT RESULT: Success: {result.get('success', False)} - Data: {has_data}")
        
        # Handle clarification requests from new orchestrator
        if result.get("requires_clarification"):
            return jsonify({
                "response": {
                    "type": "clarification",
                    "message": result["explanation"],
                    "context": {
                        "original_query": user_prompt,
                        "reasoning": result.get("reasoning", "Need more information"),
                        "thread_id": session_id,
                        "question": result["explanation"]  # For clarification context
                    }
                }
            })
        
        # Handle successful responses
        if result.get("success"):
            # Get the primary data/visualization
            content = result.get("data")
            visualizations = result.get("visualizations", [])
            analysis_results = result.get("analysis_results", {})
            
            # Determine primary response format
            response_data = {}  # Initialize to empty dict to prevent TypeError
            
            # Check for visualizations first (plots, maps)
            if visualizations:
                primary_viz = visualizations[0]  # Take first visualization
                if isinstance(primary_viz, Figure):
                    figure_dict = convert_plotly_figure_to_json(primary_viz)
                    response_data = {"type": "plotly", "data": figure_dict}
                elif isinstance(primary_viz, dict) and primary_viz.get('type') == '3d_map':
                    response_data = {"type": "3d_map", "data": primary_viz}
                elif isinstance(primary_viz, str):
                    # Check if it's a serialized Plotly JSON string
                    try:
                        import json
                        if primary_viz.strip().startswith('{') and '"data":' in primary_viz:
                            viz_dict = json.loads(primary_viz)
                            response_data = {"type": "plotly", "data": viz_dict}
                    except:
                        pass # Not JSON or invalid, fall through
            
            # Check for analysis results with HTML tables
            elif analysis_results and isinstance(analysis_results, dict):
                # Look for HTML content in analysis results
                html_content = None
                for key, value in analysis_results.items():
                    if isinstance(value, str) and any(keyword in value for keyword in ["<div", "<table", "teal-table-container"]):
                        html_content = value
                        break
                
                if html_content:
                    response_data = {"type": "html", "data": html_content}
                else:
                    # Use the robust output formatter instead of the legacy internal method
                    formatted_analysis = orchestrator.output_formatter.format_analysis_results_as_html(analysis_results)
                    response_data = {"type": "text", "data": formatted_analysis}
            
            # Check main data content
            elif content is not None:
                response_data = {}  # Initialize default
                if isinstance(content, dict) and content.get('type') == '3d_map':
                    response_data = {"type": "3d_map", "data": content}
                elif isinstance(content, Figure):
                    figure_dict = convert_plotly_figure_to_json(content)
                    response_data = {"type": "plotly", "data": figure_dict}
                elif isinstance(content, str) and any(keyword in content for keyword in ["<div", "<table", "teal-table-container"]):
                    response_data = {"type": "html", "data": content}
                elif isinstance(content, str):
                    # Check if it's a serialized Plotly JSON string
                    is_plotly_json = False
                    cleaned_content = content.strip()
                    
                    # Remove markdown code blocks if present
                    if cleaned_content.startswith("```"):
                        first_newline = cleaned_content.find('\n')
                        if first_newline != -1:
                            cleaned_content = cleaned_content[first_newline+1:]
                        else:
                            cleaned_content = cleaned_content[3:]
                        if cleaned_content.endswith("```"):
                            cleaned_content = cleaned_content[:-3]
                    
                    cleaned_content = cleaned_content.strip()
                    
                    try:
                        if (cleaned_content.startswith('{') and cleaned_content.endswith('}')):
                            import json
                            viz_dict = json.loads(cleaned_content)
                            if isinstance(viz_dict, dict) and ('data' in viz_dict or 'layout' in viz_dict):
                                response_data = {"type": "plotly", "data": viz_dict}
                                is_plotly_json = True
                    except:
                        pass
                        
                    if not is_plotly_json:
                        response_data = {"type": "text", "data": content}
                else:
                    response_data = {"type": "text", "data": str(content)}
            
            # Fallback to explanation
            else:
                explanation = result.get("explanation", "Task completed successfully")
                response_data = {"type": "text", "data": explanation}
            
            # Add reasoning and metadata
            response_data["reasoning"] = {
                "intent": "intelligent_analysis",
                "confidence": 1.0,
                "tasks_executed": len(result.get("tasks_completed", []))
            }
            
            # Add analysis metadata if available
            if analysis_results:
                response_data["analysis_metadata"] = {
                    "correlation_found": "correlation" in str(analysis_results).lower(),
                    "summary_stats": "mean" in str(analysis_results).lower() or "std" in str(analysis_results).lower(),
                    "has_visualizations": bool(visualizations)
                }
            
            # Add output format options from orchestrator for filter/prediction results
            # Only exclude format options for standalone explaining/comparison results
            should_show_format_options = True
            if (response_data and response_data.get("type") == "html" and 
                ("explaining" in str(response_data.get("data", "")).lower() or 
                 "explanation-content" in str(response_data.get("data", "")))):
                should_show_format_options = False
                
            if should_show_format_options:
                try:
                    output_options = orchestrator.get_output_options()
                    if output_options and output_options.get('options'):
                        response_data['output_options'] = output_options
                        # Only require choice if multiple options exist
                        if len(output_options['options']) > 1:
                            response_data['requires_user_choice'] = True
                except Exception as e:
                    print(f"🔧 OUTPUT OPTIONS ERROR: {e}")
            
            return jsonify({"response": response_data})
        
        # Handle errors
        else:
            error_message = result.get("explanation", "An error occurred during processing")
            return jsonify({
                "response": {
                    "type": "error", 
                    "data": error_message
                }
            })
        
    except Exception as e:
        logging.error(f"Error in smart chat for session {session_id}: {e}", exc_info=True)
        return jsonify({"response": {"type": "error", "data": "An internal error occurred in smart processing."}}), 500


@app.route('/change_output_format', methods=['POST'])
def change_output_format():
    """Format change for smart orchestrator."""
    session_id = session.get('session_id')
    format_type = request.json.get('format')
    
    if not session_id or session_id not in orchestrator_instances:
        return jsonify({"error": "No active session"}), 400
    
    orchestrator = orchestrator_instances[session_id]
    
    try:
        result = orchestrator.change_output_format(format_type)
        
        # Handle result formatting - same logic as main endpoint
        print(f"🎨 FORMAT CHANGE: Result type: {type(result)}")
        print(f"🎨 FORMAT CHANGE: Format requested: {format_type}")
        
        # Handle new orchestrator response format
        if isinstance(result, dict) and result.get("success"):
            content = result.get("data")
            visualizations = result.get("visualizations", [])
            
            if visualizations:
                primary_viz = visualizations[0]
                if isinstance(primary_viz, Figure):
                    figure_dict = convert_plotly_figure_to_json(primary_viz)
                    response_data = {"type": "plotly", "data": figure_dict}
                elif isinstance(primary_viz, dict) and primary_viz.get('type') == '3d_map':
                    response_data = {"type": "3d_map", "data": primary_viz}
            elif content:
                if isinstance(content, dict) and ('data' in content and 'layout' in content):
                    response_data = {"type": "plotly", "data": content}
                elif isinstance(content, str):
                    # Check for HTML content (tables, chat bubbles, or teal containers)
                    if any(keyword in content for keyword in ["<div", "<table", "teal-table-container", "chat-bubble-assistant"]):
                        response_data = {"type": "html", "data": content}
                    else:
                        # Improved Plotly JSON detection for strings
                        is_plotly_json = False
                        cleaned_content = content.strip()
                        
                        # Remove markdown code blocks if present
                        if cleaned_content.startswith("```"):
                            first_newline = cleaned_content.find('\n')
                            if first_newline != -1:
                                cleaned_content = cleaned_content[first_newline+1:]
                            else:
                                cleaned_content = cleaned_content[3:]
                            if cleaned_content.endswith("```"):
                                cleaned_content = cleaned_content[:-3]
                        
                        cleaned_content = cleaned_content.strip()
                        
                        try:
                            if (cleaned_content.startswith('{') and cleaned_content.endswith('}')):
                                import json
                                viz_dict = json.loads(cleaned_content)
                                if isinstance(viz_dict, dict) and ('data' in viz_dict or 'layout' in viz_dict):
                                    response_data = {"type": "plotly", "data": viz_dict}
                                    is_plotly_json = True
                        except:
                            pass
                            
                        if not is_plotly_json:
                            response_data = {"type": "text", "data": content}
                            
                elif isinstance(content, dict) and content.get('type') == '3d_map':
                    response_data = {"type": "3d_map", "data": content}
                else:
                    response_data = {"type": "text", "data": str(content)}
            else:
                explanation = result.get("explanation", "Format changed successfully")
                response_data = {"type": "text", "data": explanation}
        
        # Fallback for legacy format or direct results
        elif isinstance(result, dict) and ('data' in result and 'layout' in result):
            # This is a Plotly figure dictionary from format switching
            print("✅ FORMAT CHANGE: Detected Plotly figure dict")
            response_data = {"type": "plotly", "data": result}
        elif isinstance(result, str):
            # Check for HTML content (tables, chat bubbles, or teal containers)
            if any(keyword in result for keyword in ["<div", "<table", "teal-table-container", "chat-bubble-assistant"]):
                response_data = {"type": "html", "data": result}
            else:
                response_data = {"type": "text", "data": result}
        elif isinstance(result, dict) and result.get('type') == '3d_map':
            response_data = {"type": "3d_map", "data": result}
        else:
            response_data = {"type": "text", "data": str(result)}
        
        return jsonify({"response": response_data})
        
    except Exception as e:
        logging.error(f"Error changing format in smart orchestrator: {e}")
        return jsonify({"error": "Format change failed"}), 500


@app.route('/get_output_options', methods=['GET'])
def get_output_options():
    """Get available output format options for the last result."""
    session_id = session.get('session_id')
    
    if not session_id or session_id not in orchestrator_instances:
        return jsonify({"options": [], "message": "No active session"}), 200
    
    orchestrator = orchestrator_instances[session_id]
    options = orchestrator.get_output_options()
    
    return jsonify(options)

@app.route('/get_map_config', methods=['GET'])
def get_map_config():
    """Get map configuration from environment variables."""
    import os
    
    map_config = {
        'webscene_id': os.getenv('ESRI_MAP_ID', 'cbf10c82aa634bc3b135698b64c2ff18'),
        'username': os.getenv('ESRI_USERNAME', 'e221022'),
        'portal_url': 'https://metu2.maps.arcgis.com',
        'building_layer_url': None
    }
    
    return jsonify(map_config)

@app.route('/session/end', methods=['POST'])
def end_session():
    """Clean up a session's resources."""
    session_id = session.get('session_id')
    if session_id and session_id in orchestrator_instances:
        orchestrator = orchestrator_instances[session_id]
        logging.info(f"Ending session {session_id}. Cleaning up all resources including manual memory.")
        
        # This will clean up:
        # - Database connections
        # - Session database
        # - Manual memory storage
        # - All cached data
        orchestrator.cleanup()
        del orchestrator_instances[session_id]
        session.clear()
    
    return jsonify({"status": "session cleaned up"})

@app.route('/get_reasoning_stream', methods=['GET'])
def get_reasoning_stream():
    """Stream reasoning messages from task decomposer"""
    session_id = session.get('session_id')
    
    if not session_id:
        return jsonify({"reasoning_updates": []})
    
    # Get reasoning messages for this session
    reasoning_messages = reasoning_stream_manager.get_reasoning(session_id)
    
    return jsonify({"reasoning_updates": reasoning_messages})

@app.route('/debug/session_info', methods=['GET'])
def debug_session_info():
    """Debug endpoint to see session information."""
    session_id = session.get('session_id')
    
    if not session_id or session_id not in orchestrator_instances:
        return jsonify({"error": "No active session"})
    
    orchestrator = orchestrator_instances[session_id]
    
    # Get debug information about the session
    debug_info = {
        "session_id": session_id,
        "chat_history_length": len(orchestrator.memory.chat_history),
        "memory_entries": len(orchestrator.memory.memory_entries),
        "data_mapper_keys": list(orchestrator.data_mapper.data_store.keys()),
        "has_last_result": orchestrator.data_mapper.get_last_result_data() is not None,
        "conversation_context": orchestrator.data_mapper.conversation_context,
        "available_aliases": list(orchestrator.data_mapper.key_aliases.keys())
    }
    
    # Get additional memory information
    debug_info["recent_memory_entries"] = [
        {
            "type": entry.entry_type.value,
            "timestamp": entry.timestamp,
            "has_data": bool(entry.data)
        }
        for entry in orchestrator.memory.memory_entries[-5:]  # Last 5 entries
    ]
    
    return jsonify(debug_info)

if __name__ == '__main__':
    print("Starting UBEM-AI")
    print("=====================================")
    # Clear all existing session data on startup
    orchestrator_instances.clear()
    print(" Session data cleared - fresh start!")
    
    app.run(debug=True, port=8000)