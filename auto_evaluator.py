import subprocess
import sys
import shutil
import time
import requests
import os
import json
import signal
import uuid
from datetime import datetime

# --- Configuration ---
PROMPTS_FILE = "prompts.txt"
APP_MODULE = "app"
BASE_URL = "http://127.0.0.1:8000"
OUTPUT_DIR = "/media/icevik/01DC913B99EA2830/evaluation_results"
SERVER_STARTUP_TIMEOUT = 60
# ---------------------

def ensure_output_dir():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUTPUT_DIR, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def start_server(log_file):
    print(f"🚀 Starting server...")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    process = subprocess.Popen(
        [sys.executable, "-m", APP_MODULE],
        stdout=log_file,            # Write to the file we opened
        stderr=subprocess.STDOUT,   # Capture errors in the same file
        preexec_fn=os.setsid,
        env=env
    )
    return process

def wait_for_server():
    start_time = time.time()
    while time.time() - start_time < SERVER_STARTUP_TIMEOUT:
        try:
            response = requests.get(BASE_URL)
            if response.status_code == 200:
                print("✅ Server is ready.")
                return True
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(1)
    return False

def stop_server(process):
    print("🛑 Stopping server...")
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        process.wait(timeout=5)
    except Exception:
        pass

def notify_completion(success=True):
    """Sends a system notification and plays a sound."""
    title = "UBEM-AI Evaluation Complete"
    message = "All tests have finished running."
    icon = "dialog-information" if success else "dialog-error"
    
    # Visual Notification
    if shutil.which("notify-send"):
        try:
            subprocess.run(["notify-send", "-i", icon, title, message], check=False)
        except Exception as e:
            print(f"⚠️ Notification failed: {e}")

    # Audio Notification
    sound_file = "/usr/share/sounds/freedesktop/stereo/complete.oga" 
    # Fallback options
    if not os.path.exists(sound_file):
        sound_file = "/usr/share/sounds/alsa/Front_Center.wav"

    # Try VLC first for volume control
    if shutil.which("vlc"):
        try:
            # -I dummy: no interface
            # --play-and-exit: quit after playing
            # --gain 0.3: 30% volume (softer)
            subprocess.run(["vlc", "-I", "dummy", "--play-and-exit", "--gain", "0.3", sound_file], 
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except Exception:
            pass

    # Fallback to others
    if shutil.which("aplay") and os.path.exists(sound_file):
        try:
            subprocess.run(["aplay", "-q", sound_file], check=False)
        except Exception:
            pass
    elif shutil.which("paplay") and os.path.exists(sound_file):
        try:
            subprocess.run(["paplay", sound_file], check=False)
        except Exception:
            pass
    else:
        # Terminal beep fallback
        print("\a")


def render_content_block(title, response_data, block_id):
    """Helper to render a single content block (text, html, or plotly)."""
    res_type = response_data.get('type', 'unknown')
    content = response_data.get('data', '')
    
    html_out = f'<div class="output-section"><h3>{title} <span class="badge">{res_type}</span></h3>'
    script_out = ""

    if res_type == 'clarification':
        context = response_data.get('context', {})
        html_out += f"""
        <div class="clarification-box">
            <strong>❓ System needs clarification:</strong><br>
            {response_data.get('message', '')}
            <hr>
            <em>Reasoning: {context.get('reasoning', '')}</em>
        </div>
        """
        
    elif res_type == 'plotly' and isinstance(content, dict):
        # Unique ID for each chart
        div_id = f"plotly-chart-{block_id}"
        plotly_json = json.dumps(content)
        html_out += f'<div id="{div_id}" style="width:100%; height:500px;"></div>'
        script_out = f"""
        Plotly.newPlot('{div_id}', {plotly_json}.data, {plotly_json}.layout);
        """
        
    elif res_type in ['html', 'table'] or (isinstance(content, str) and "<" in content):
        # Render HTML directly (tables, etc)
        html_out += f'<div class="html-content">{content}</div>'
        
    elif res_type == '3d_map':
        html_out += f"""
        <div class="map-placeholder">
            <strong>🗺️ 3D Map Configuration Generated</strong><br>
            <pre>{json.dumps(content, indent=2)}</pre>
        </div>
        """
        
    else:
        # Default text/json handling
        if isinstance(content, (dict, list)):
            content = json.dumps(content, indent=2)
        
        # Escape HTML tags for plain text display
        import html
        content = html.escape(str(content))
        html_out += f'<pre>{content}</pre>'

    html_out += "</div>"
    return html_out, script_out

def generate_html_report(run_dir, index, prompt, all_results, duration, terminal_logs):
    filename = f"result_{index:03d}.html"
    filepath = os.path.join(run_dir, filename)
    
    body_content = ""
    scripts_content = ""
    
    # Process all collected results (Initial + Clarification + Formats)
    for i, (label, data) in enumerate(all_results.items()):
        html_part, script_part = render_content_block(label, data, i)
        body_content += html_part
        scripts_content += script_part

    # Ensure logs are safe for HTML
    import html
    safe_logs = html.escape(terminal_logs)

    # Note: Double braces {{ }} are needed for CSS inside an f-string
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Test #{index}: {prompt}</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #f0f2f5; margin: 0; padding: 20px; }}
            .container {{ max-width: 1100px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            h1 {{ color: #1a202c; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }}
            h3 {{ margin-top: 0; color: #2d3748; display: flex; align-items: center; justify-content: space-between; }}
            .badge {{ font-size: 0.7em; background: #e2e8f0; padding: 2px 8px; border-radius: 4px; color: #4a5568; }}
            .meta {{ color: #718096; font-size: 0.9em; margin-bottom: 20px; }}
            .prompt-box {{ background: #ebf8ff; border-left: 4px solid #4299e1; padding: 15px; margin-bottom: 30px; font-weight: bold; font-size: 1.1em; }}
            
            .output-section {{ border: 1px solid #e2e8f0; padding: 20px; border-radius: 6px; margin-bottom: 30px; background: #fff; }}
            .clarification-box {{ background: #fffaf0; border-left: 4px solid #ed8936; padding: 15px; }}
            .map-placeholder {{ background: #f0fff4; border: 1px solid #c6f6d5; padding: 15px; border-radius: 4px; color: #276749; }}
            
            pre {{ white-space: pre-wrap; word-wrap: break-word; background: #f7fafc; padding: 10px; border-radius: 4px; }}
            .html-content {{ overflow-x: auto; }}
            
            /* Injected Table Styles */
            .teal-table-container {{ margin-top: 10px; border: 1px solid #e2e8f0; border-radius: 6px; overflow: hidden; }}
            .table-header {{ background: #319795; color: white; padding: 10px 15px; }}
            .table-title {{ margin: 0; font-size: 1em; }}
            .df-scroll-teal {{ overflow-x: auto; max-height: 500px; }}
            table {{ width: 100%; border-collapse: collapse; font-size: 0.9em; }}
            th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
            th {{ background-color: #f7fafc; font-weight: 600; }}
            tr:nth-child(even) {{ background-color: #f7fafc; }}

            /* Terminal Log Styles */
            .terminal-section {{ margin-top: 40px; border-top: 2px dashed #cbd5e0; padding-top: 20px; }}
            .terminal-logs {{ 
                background: #1e1e1e; 
                color: #d4d4d4; 
                padding: 15px; 
                border-radius: 6px; 
                font-family: 'Consolas', 'Monaco', monospace; 
                font-size: 0.85em;
                overflow-x: auto;
                max-height: 400px;
                white-space: pre-wrap;
            }}
            details > summary {{ cursor: pointer; font-weight: bold; color: #4a5568; margin-bottom: 10px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="meta">Test ID: {index} | Duration: {duration:.2f}s | <a href="index.html">Back to Index</a></div>
            
            <h1>Evaluation Report</h1>
            
            <div class="prompt-box">User Prompt: "{prompt}"</div>
            
            {body_content}
            
            <div class="terminal-section">
                <details>
                    <summary>🖥️ Server Terminal Output (Click to expand)</summary>
                    <pre class="terminal-logs">{safe_logs}</pre>
                </details>
            </div>
            
        </div>
        <script>
            {scripts_content}
        </script>
    </body>
    </html>
    """
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(html)
    return filename

def create_index_file(run_dir, results):
    rows = ""
    for r in results:
        status_color = "#38a169" if r['success'] else "#e53e3e"
        format_badges = "".join([f'<span style="font-size:0.8em; background:#edf2f7; padding:2px 5px; margin-right:3px; border-radius:3px;">{f}</span>' for f in r['formats_found']])
        
        rows += f"""
        <tr>
            <td>{r['id']}</td>
            <td><a href="{r['file']}">{r['prompt']}</a></td>
            <td style="color:{status_color}; font-weight:bold;">{r['status']}</td>
            <td>{format_badges}</td>
            <td>{r['duration']:.2f}s</td>
        </tr>
        """
        
    html = f"""
    <html>
    <head>
        <title>UBEM-AI Evaluation Index</title>
        <style>
            body {{ font-family: sans-serif; padding: 30px; max-width: 1200px; margin: 0 auto; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
            th {{ text-align: left; background: #f7fafc; color: #4a5568; }}
            th, td {{ padding: 15px; border-bottom: 1px solid #e2e8f0; }}
            tr:hover {{ background-color: #f8f9fa; }}
            a {{ text-decoration: none; color: #3182ce; font-weight: 600; }}
            h1 {{ color: #2d3748; }}
        </style>
    </head>
    <body>
        <h1>🛡️ UBEM-AI Evaluation Report</h1>
        <p>Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
        <table>
            <thead><tr><th>ID</th><th>Prompt</th><th>Status</th><th>Formats Retrieved</th><th>Time</th></tr></thead>
            <tbody>{rows}</tbody>
        </table>
    </body>
    </html>
    """
    with open(os.path.join(run_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

def main():
    if not os.path.exists(PROMPTS_FILE):
        print(f"❌ Error: {PROMPTS_FILE} not found.")
        return

    run_dir = ensure_output_dir()
    print(f"📂 Saving results to: {run_dir}")
    
    with open(PROMPTS_FILE, "r") as f:
        prompts = [line.strip() for line in f if line.strip()]

    results_summary = []

    for i, prompt in enumerate(prompts, 1):
        print(f"\n--- Running Test {i}/{len(prompts)}: '{prompt}' ---")
        
        # Define log path
        log_filename = os.path.join(run_dir, f"server_log_{i:03d}.txt")
        
        # Open file to capture output
        with open(log_filename, "w", encoding="utf-8") as log_file:
            server_process = start_server(log_file)
            
            if not wait_for_server():
                print("❌ Server failed to start. Skipping...")
                stop_server(server_process)
                continue
                
            start_req = time.time()
            
            # Dictionary to store ordered results
            captured_outputs = {}
            formats_found = []
            status_label = "Success"
            is_success = False

            # Use a session
            session = requests.Session()
            
            try:
                # 1. Send Main Chat Request
                print("   📨 Sending prompt...")
                res = session.post(f"{BASE_URL}/chat", json={"prompt": prompt})
                
                if res.status_code != 200:
                    captured_outputs["Error"] = {"type": "error", "data": f"HTTP {res.status_code}"}
                    status_label = "HTTP Error"
                else:
                    initial_data = res.json().get('response', {})
                    resp_type = initial_data.get('type')
                    
                    # Check for Clarification
                    if resp_type == 'clarification':
                        print("   ❓ Clarification required.")
                        captured_outputs["Clarification Request"] = initial_data
                        status_label = "Clarification"
                        is_success = True
                    else:
                        # Save Initial Response
                        print(f"   ✅ Initial response received ({resp_type})")
                        captured_outputs["1. Initial Response"] = initial_data
                        is_success = True
                        
                        # 2. Check Available Options
                        print("   🔍 Checking for alternative formats...")
                        try:
                            opts_res = session.get(f"{BASE_URL}/get_output_options")
                            if opts_res.status_code == 200:
                                options_data = opts_res.json()
                                available_options = options_data.get('options', [])
                                formats_found = available_options
                                
                                print(f"   📊 Found {len(available_options)} formats: {available_options}")
                                
                                # 3. Fetch Every Option
                                for idx, fmt in enumerate(available_options):
                                    print(f"      ⬇️ Fetching format: {fmt}")
                                    fmt_res = session.post(f"{BASE_URL}/change_output_format", json={"format": fmt})
                                    if fmt_res.status_code == 200:
                                        fmt_data = fmt_res.json().get('response', {})
                                        captured_outputs[f"{idx+2}. Format: {fmt}"] = fmt_data
                                    else:
                                        print(f"      ⚠️ Failed to fetch {fmt}")
                        except Exception as e:
                            print(f"      ⚠️ Error fetching options: {e}")

            except Exception as e:
                captured_outputs["System Error"] = {"type": "error", "data": str(e)}
                status_label = "Script Error"
                
            duration = time.time() - start_req
            stop_server(server_process)

        # NOW read the log file back to memory
        try:
            with open(log_filename, "r", encoding="utf-8", errors="replace") as f:
                terminal_content = f.read()
        except Exception as e:
            terminal_content = f"Error reading logs: {e}"
        
        # Pass terminal_content to the generator
        filename = generate_html_report(run_dir, i, prompt, captured_outputs, duration, terminal_content)
        
        results_summary.append({
            "id": i,
            "prompt": prompt,
            "file": filename,
            "status": status_label,
            "formats_found": formats_found,
            "duration": duration,
            "success": is_success
        })
        
        time.sleep(2)

    create_index_file(run_dir, results_summary)
    print(f"\n✨ Evaluation Complete! Open {os.path.join(run_dir, 'index.html')}")
    notify_completion()

if __name__ == "__main__":
    main()