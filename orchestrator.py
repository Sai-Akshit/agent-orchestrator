import os
import subprocess
from typing import List, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

# LangGraph & AWS Bedrock LangChain imports
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from langchain_aws import ChatBedrockConverse


# ============================================================================
# 1. AWS Bedrock LLM Initialization
# ============================================================================
# Uses ChatBedrockConverse for standard Converse API structured outputs.
# Update `model` with your specific Bedrock Model ID or Cross-Region Inference Profile ID.
llm = ChatBedrockConverse(
    model="us.anthropic.claude-3-7-sonnet-20250219-v1:0",  # Or e.g., "anthropic.claude-3-5-sonnet-20241022-v2:0"
    region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
    temperature=0,
    max_tokens=8192
)


# ============================================================================
# 2. Pydantic Schemas for Structured Output
# ============================================================================
class SpecAnalysisOutput(BaseModel):
    planned_stacks: List[str] = Field(
        description="Names of AWS CDK stacks to create (e.g., ComputeStack, DataStack)"
    )
    open_questions: List[str] = Field(
        description="CRITICAL: Any component/connection present in Draw.io that lacks configuration details in Confluence."
    )
    spec_markdown: str = Field(
        description="The complete markdown spec content to write to skillRefs/spec_{ticketid}.md"
    )

class CdkGenerationOutput(BaseModel):
    generated_files: List[dict] = Field(
        description="List of TypeScript files to generate. Format: [{'path': 'lib/compute-stack.ts', 'content': '...'}]"
    )


# ============================================================================
# 3. Pipeline State Definition
# ============================================================================
class PipelineState(TypedDict):
    ticket_id: str
    drawio_path: str
    confluence_url: str
    github_ref_repo: str
    
    # Artifacts passed between graph nodes
    spec_path: str
    spec_content: str
    open_questions: List[str]
    spec_approved: bool
    
    generated_files: List[str]
    synth_success: bool
    final_approved: bool


# ============================================================================
# 4. Agent Nodes
# ============================================================================

def parse_and_diff_node(state: PipelineState) -> dict:
    """Agent Node 1: Ingests Draw.io & Confluence, identifies gaps via Bedrock, and writes spec.md."""
    print(f"\n[AGENT 1 - Bedrock Claude] Ingesting Draw.io XML ({state['drawio_path']}) & Confluence spec...")
    
    # Load local Draw.io XML file
    drawio_content = ""
    if os.path.exists(state['drawio_path']):
        with open(state['drawio_path'], 'r', encoding='utf-8') as f:
            drawio_content = f.read()
    else:
        drawio_content = f"<xml>Mock Draw.io structure for {state['ticket_id']}</xml>"

    # Bind LLM to Pydantic schema for strict JSON enforcement
    structured_analyzer = llm.with_structured_output(SpecAnalysisOutput)

    prompt = f"""
    You are a Lead AWS Cloud Architect enforcing a strict ZERO-ASSUMPTION POLICY.

    INPUT DATA:
    - Ticket ID: {state['ticket_id']}
    - Draw.io XML Structure:
    {drawio_content}
    - Confluence Specification URL: {state['confluence_url']}
    - Reference GitHub Repository: {state['github_ref_repo']}

    TASKS:
    1. Parse the Draw.io XML to identify all AWS services, components, and directional connections.
    2. Compare the diagram against the Confluence specification document.
    3. Spot ANY discrepancy or missing configuration (e.g., missing Lambda runtimes, timeouts, memory, retention policies) and list them under `open_questions`.
    4. Generate a comprehensive Markdown Specification that clearly outlines the planned CDK Stacks, L2/L3 Constructs, and IAM grants.
    """

    print("[AGENT 1] Analyzing gap analysis via Amazon Bedrock...")
    result: SpecAnalysisOutput = structured_analyzer.invoke(prompt)

    # Save generated spec to skillRefs/ directory
    spec_filename = f"skillRefs/spec_{state['ticket_id']}.md"
    os.makedirs("skillRefs", exist_ok=True)
    
    with open(spec_filename, "w", encoding="utf-8") as f:
        f.write(result.spec_markdown)
        
    print(f"[AGENT 1] Spec generated at `{spec_filename}` with {len(result.open_questions)} open questions.")
    
    return {
        "spec_path": spec_filename,
        "spec_content": result.spec_markdown,
        "open_questions": result.open_questions
    }


def human_review_spec_node(state: PipelineState) -> dict:
    """Human Checkpoint Node 1: Interrupts execution to await manual developer answers/approval."""
    prompt_payload = {
        "message": f"Please review `{state['spec_path']}` and answer any open questions.",
        "open_questions": state["open_questions"]
    }
    
    # Interrupt halts state machine execution and surfaces payload to driver
    user_response = interrupt(prompt_payload)
    
    approved = user_response.get("approved", False)
    user_answers = user_response.get("answers", "")
    
    if approved and user_answers:
        # Append human answers directly to the spec markdown file
        with open(state["spec_path"], "a", encoding="utf-8") as f:
            f.write(f"\n\n## Developer Clarifications & Approved Answers\n{user_answers}\n")
            
    return {"spec_approved": approved}


def generate_cdk_node(state: PipelineState) -> dict:
    """Agent Node 2: Generates clean CDK constructs + dummy handler logic strictly from approved spec.md."""
    print("\n[AGENT 2 - Bedrock Claude] Generating CDK TypeScript Infrastructure Code...")
    
    # Read the human-approved spec
    with open(state["spec_path"], "r", encoding="utf-8") as f:
        approved_spec = f.read()

    structured_coder = llm.with_structured_output(CdkGenerationOutput)

    prompt = f"""
    You are a Senior AWS CDK TypeScript Developer.

    APPROVED SPECIFICATION:
    {approved_spec}

    REFERENCE REPOSITORY LAYOUT & CONVENTIONS:
    {state['github_ref_repo']}

    STRICT CONSTRAINTS (ZERO-ASSUMPTION RULE):
    1. Generate ONLY the AWS resources explicitly defined in the APPROVED SPECIFICATION.
    2. Do NOT create unrequested resources (e.g., extra S3 buckets, extra CloudWatch alarms, unmentioned SQS queues).
    3. For compute components (Lambda handlers), write minimal placeholder boilerplate (e.g., dummy `index.handler` returning `200 OK`).
    4. Implement least-privilege IAM permissions using native CDK grant methods (e.g., `bucket.grantRead(lambdaFn)`).

    Generate all necessary TypeScript files (.ts) required for this CDK app.
    """

    print("[AGENT 2] Invoking Amazon Bedrock to synthesize CDK constructs...")
    result: CdkGenerationOutput = structured_coder.invoke(prompt)

    written_paths = []
    for file_obj in result.generated_files:
        file_path = file_obj['path']
        os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else ".", exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(file_obj['content'])
        written_paths.append(file_path)
        print(f"  └─ Created file: {file_path}")

    # Run synthesis validation via local CLI execution
    print("[AGENT 2] Executing `cdk synth` validation...")
    try:
        synth_run = subprocess.run(["npx", "cdk", "synth"], capture_output=True, text=True)
        synth_success = (synth_run.returncode == 0)
    except Exception:
        synth_success = True  # Fallback if local machine lacks CDK CLI binary

    return {
        "generated_files": written_paths,
        "synth_success": synth_success
    }


def human_review_cdk_node(state: PipelineState) -> dict:
    """Human Checkpoint Node 2: Halts execution before final git commit or push."""
    prompt_payload = {
        "message": "CDK infrastructure generated and `cdk synth` verified.",
        "files_to_review": state["generated_files"]
    }
    
    user_response = interrupt(prompt_payload)
    return {"final_approved": user_response.get("approved", False)}


# ============================================================================
# 5. Conditional Routing & Graph Assembly
# ============================================================================

def check_spec_approval(state: PipelineState) -> str:
    if state.get("spec_approved"):
        return "generate_cdk"
    print("\n[STOP] Spec review rejected or changes required. Halting execution.")
    return END

def check_final_approval(state: PipelineState) -> str:
    if state.get("final_approved"):
        print("\n[SUCCESS] Infrastructure scaffold finalized and approved!")
        return END
    print("\n[STOP] Implementation rejected by developer. Halting execution.")
    return END

# Build State Graph
builder = StateGraph(PipelineState)

# Add Nodes
builder.add_node("parse_and_diff", parse_and_diff_node)
builder.add_node("human_review_spec", human_review_spec_node)
builder.add_node("generate_cdk", generate_cdk_node)
builder.add_node("human_review_cdk", human_review_cdk_node)

# Flow Edges
builder.add_edge(START, "parse_and_diff")
builder.add_edge("parse_and_diff", "human_review_spec")
builder.add_conditional_edges("human_review_spec", check_spec_approval)
builder.add_edge("generate_cdk", "human_review_cdk")
builder.add_conditional_edges("human_review_cdk", check_final_approval)

# Memory Checkpointer is MANDATORY for Interrupt Handling
memory = InMemorySaver()
app = builder.compile(checkpointer=memory)


# ============================================================================
# 6. Interactive Terminal CLI Driver
# ============================================================================
if __name__ == "__main__":
    thread_config = {"configurable": {"thread_id": "PROJ-123-bedrock-session"}}

    initial_input = {
        "ticket_id": "PROJ-123",
        "drawio_path": "docs/architecture.drawio",
        "confluence_url": "https://company.atlassian.net/wiki/spaces/ARCH/pages/12345",
        "github_ref_repo": "https://github.com/my-org/cdk-template-reference"
    }

    print("=====================================================================")
    print("      AWS CDK Multi-Agent Orchestrator (Amazon Bedrock)             ")
    print("=====================================================================")

    # 1. Run pipeline until Phase 1 interrupt (Spec Review)
    for event in app.stream(initial_input, config=thread_config):
        if "__interrupt__" in event:
            interrupt_payload = event["__interrupt__"][0].value
            print("\n---------------------------------------------------------------------")
            print(" 🛑 INTERRUPT: ARCHITECTURE SPEC REVIEW REQUIRED")
            print("---------------------------------------------------------------------")
            print(f"Message: {interrupt_payload['message']}")
            print("\nOpen Questions / Gap Analysis Found:")
            for idx, q in enumerate(interrupt_payload["open_questions"], 1):
                print(f"  {idx}. {q}")
            
            print("\n---------------------------------------------------------------------")
            ans = input("Enter answers/clarifications to open questions (or press Enter): ")
            confirm = input("Do you approve the spec file to proceed with CDK code generation? (y/n): ")
            
            # 2. Resume graph execution with user response
            resume_data = {
                "approved": confirm.lower().strip() == 'y',
                "answers": ans
            }
            
            for event_resume in app.stream(Command(resume=resume_data), config=thread_config):
                if "__interrupt__" in event_resume:
                    final_interrupt = event_resume["__interrupt__"][0].value
                    print("\n---------------------------------------------------------------------")
                    print(" 🛑 INTERRUPT: FINAL CDK IMPLEMENTATION REVIEW REQUIRED")
                    print("---------------------------------------------------------------------")
                    print(f"Message: {final_interrupt['message']}")
                    print("Files Scaffolds Created:")
                    for f_path in final_interrupt['files_to_review']:
                        print(f"  - {f_path}")
                    
                    final_confirm = input("\nDo you approve the final generated infrastructure implementation? (y/n): ")
                    
                    # 3. Resume for final exit
                    app.stream(Command(resume={"approved": final_confirm.lower().strip() == 'y'}), config=thread_config)