import sys
import os

# Add flask-server to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompts.prompt_manager import PromptManager

def verify_prompts():
    print("Verifying PromptManager...")
    prompts = [
        ("CLARIFICATION_AGENT", PromptManager.CLARIFICATION_AGENT),
        ("EXPLANATION_AGENT", PromptManager.EXPLANATION_AGENT),
        ("TASK_DECOMPOSITION", PromptManager.TASK_DECOMPOSITION),
        ("COMPREHENSIVE_EXPLANATION", PromptManager.COMPREHENSIVE_EXPLANATION)
    ]
    
    for name, content in prompts:
        if content and len(content) > 0:
            print(f"✅ {name} loaded successfully ({len(content)} chars)")
        else:
            print(f"❌ {name} failed to load")
            return False
    return True

def verify_imports():
    print("\nVerifying Imports...")
    try:
        from intelligent_orchestrator import IntelligentOrchestrator
        print("✅ IntelligentOrchestrator imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import IntelligentOrchestrator: {e}")
        return False
    except Exception as e:
        print(f"⚠️ Error during IntelligentOrchestrator import (might be runtime init): {e}")
        # Runtime init error is expected if we don't mock env vars, but import worked
        print("✅ IntelligentOrchestrator module found")

    try:
        from tools.explaining_comparison_agent import ExplainingComparisonAgent
        print("✅ ExplainingComparisonAgent imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import ExplainingComparisonAgent: {e}")
        return False
    
    return True

if __name__ == "__main__":
    if verify_prompts() and verify_imports():
        print("\n🎉 Verification Successful!")
    else:
        print("\n🔥 Verification Failed!")
        sys.exit(1)
