"""
Personal Agent Twin with Memory and Tools - Day 2
==================================================

This extends Day 1 by adding:
- Memory (Short-Term, Long-Term, Entity, Contextual)
- Tools from CrewAI collection
- Custom tool creation

Students: Follow the steps to add memory and tools to your agent!
"""

from crewai import Agent, Task, Crew, LLM
from crewai.tools import BaseTool
from crewai_tools import (
    DirectoryReadTool, 
    FileReadTool, 
    SerperDevTool, 
    WebsiteSearchTool, 
    YoutubeVideoSearchTool,
    YoutubeChannelSearchTool,
    DallETool,
    VisionTool,
    BrowserbaseLoadTool
)
from pydantic import BaseModel, Field
from typing import Type
from dotenv import load_dotenv
import os

load_dotenv()
os.environ["OPENAI_API_KEY"] = "sk-dummy-key-to-bypass-validator"

# ==============================================================================
# STEP 1: Configure your LLM (same as Day 1)
# ==============================================================================

llm = LLM(
    # model="openai/gpt-4o-mini",  # The AI model to use
    model=os.getenv("MODEL", "groq/openai/gpt-oss-20b"),
    temperature=0.7,              # Controls creativity (0.0 = focused, 1.0 = creative)
)



# ==============================================================================
# STEP 2: Define Tools (Configured to use Local CPU Embeddings instead of OpenAI)
# ==============================================================================

# Shared local embedding config so NONE of the RAG tools call OpenAI!
local_rag_config = {
    "embedding_model": {
        "provider": "sentence-transformer",
        "config": {
            "model_name": "all-MiniLM-L6-v2",
            "device": "cpu",
        },
    }
}

# Tool 1: Directory Reading
# docs_tool = DirectoryReadTool(directory='./blog-posts')

# Tool 2: File Reading
file_tool = FileReadTool()

# Tool 3: Website Search (RAG-based)
web_rag_tool = WebsiteSearchTool(config=local_rag_config)

# Tool 4: YouTube Video Search (RAG-based)
youtube_video_tool = YoutubeVideoSearchTool(config=local_rag_config)

# Tool 5: YouTube Channel Search (RAG-based)
youtube_channel_tool = YoutubeChannelSearchTool(config=local_rag_config)

# Tool 6 & 7: DALL-E and Vision require a real OpenAI key (disabled for Groq-only setup)
# dalle_tool = DallETool()
# vision_tool = VisionTool()

# Tool 8: Browserbase Load Tool (Optional - only loads if real keys are set)
browserbase_tool = None
# if os.getenv('BROWSERBASE_API_KEY') and os.getenv('BROWSERBASE_PROJECT_ID'):
   #  browserbase_tool = BrowserbaseLoadTool()

# Tool 9: Web Search (Optional - free key at https://serper.dev)
search_tool = None
if os.getenv('SERPER_API_KEY'):
    search_tool = SerperDevTool()

# ==============================================================================
# STEP 3: Create Custom Tool
# ==============================================================================

class CalculatorInput(BaseModel):
    """Input schema for Calculator tool."""
    expression: str = Field(..., description="Mathematical expression to evaluate")

class CalculatorTool(BaseTool):
    name: str = "calculator"
    description: str = "Performs mathematical calculations. Use for any math operations."
    args_schema: Type[BaseModel] = CalculatorInput
    
    def _run(self, expression: str) -> str:
        """Execute the calculation."""
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return f"Result: {result}"
        except Exception as e:
            return f"Error: {str(e)}"

calculator_tool = CalculatorTool()

# ==============================================================================
# STEP 4: Create Agent with Memory and Tools
# ==============================================================================

available_tools = [
    # docs_tool,
    file_tool,
    web_rag_tool,
    youtube_video_tool,
    youtube_channel_tool,
    calculator_tool
]

if search_tool:
    available_tools.append(search_tool)
if browserbase_tool:
    available_tools.append(browserbase_tool)

my_agent_twin = Agent(
    role="Personal Digital Twin with Memory and Tools",
    goal="Answer questions about me, remember our conversations, and use tools when needed",
    backstory="""
    You are the digital twin of a student learning AI and CrewAI.
    
    Here's what you know about me:
    - I'm a student in the MIT IAP NANDA course
    - I'm learning about AI agents, memory systems, and tools
    - I love experimenting with new AI technologies
    - My favorite programming language is Python
    - I'm building this as part of a 5-day intensive course
    """,
    tools=available_tools,
    llm=llm,
    verbose=True,
)

# ==============================================================================
# STEP 5: Create Task
# ==============================================================================

answer_question_task = Task(
    description="""
    Answer the following question: {question}
    
    Use your memory to recall relevant context from our conversation.
    Use your tools when you need external information or calculations.
    Provide accurate, helpful responses based on your backstory and tools.
    """,
    expected_output="A clear, context-aware answer using memory and tools as needed",
    agent=my_agent_twin,
)

# ==============================================================================
# STEP 6: Create Crew with Memory Enabled (Using Local Embedder!)
# ==============================================================================

my_crew = Crew(
    agents=[my_agent_twin],
    tasks=[answer_question_task],
    memory=True,
    embedder={
        "provider": "sentence-transformer",
        "config": {
            "model_name": "all-MiniLM-L6-v2",
        }
    },
    verbose=True,
)


















# ==============================================================================
# STEP 7: Run Your Agent Twin with Memory!
# ==============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("Personal Agent Twin - Day 2: Memory + Tools")
    print("="*70 + "\n")
    
    # Interactive mode
    print("Ask me questions! I'll remember our conversation and use tools when needed.")
    print("Type 'quit' to exit.\n")
    
    while True:
        question = input("You: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye! I'll remember this conversation.\n")
            break
        
        if not question:
            continue
        
        result = my_crew.kickoff(inputs={"question": question})
        print(f"\nAgent: {result.raw}\n")

