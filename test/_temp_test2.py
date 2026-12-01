from jet.adapters.crewai.factory import create_llm
from jet.adapters.llama_cpp.config import LLM_MODEL_LG

llm = create_llm(LLM_MODEL_LG)

from crewai import Agent, Crew, Process, Task


class DocumentFilterCrew:
    def __init__(self, topics, documents):
        self.topics = topics
        self.documents = documents

    def _create_agents(self):
        # Agent 1: The Semantic Analyzer (Looks for deep meaning)
        self.semantic_analyst = Agent(
            role="Semantic Relevance Analyst",
            goal="Analyze document descriptions and titles to find deep semantic connections to the provided topics.",
            backstory="""You are an expert researcher. You look beyond simple keywords to understand 
            if a document truly addresses the core concepts of a topic. You are precise and conservative; 
            you only mark a document as relevant if you are sure.""",
            allow_delegation=False,
            llm=llm,
            verbose=True,
        )

        # Agent 2: The Keyword Matcher (Looks for explicit mentions)
        self.keyword_matcher = Agent(
            role="Keyword & Title Specialist",
            goal="Identify documents that explicitly mention the topics in their titles or descriptions.",
            backstory="""You are a meticulous librarian. You focus on exact matches and clear indicators 
            in the document metadata. You ensure nothing obvious is missed.""",
            allow_delegation=False,
            llm=llm,
            verbose=True,
        )

        # Agent 3: The Manager (Synthesizes results)
        self.manager = Agent(
            role="Document Classification Manager",
            goal="Oversee the classification process and produce a final, accurate list of relevant document IDs.",
            backstory="""You are a senior project manager. You receive inputs from your specialists, 
            resolve any conflicts between their findings, and ensure the final output strictly follows 
            the required format.""",
            allow_delegation=True,
            llm=llm,
            verbose=True,
        )

    def _create_tasks(self):
        # Task for Semantic Analyst
        task_semantic = Task(
            description=f"""
            Review the following documents against these TOPICS: {self.topics}.
            
            DOCUMENTS:
            {self.documents}

            For each document, determine if it is semantically relevant to ANY of the topics.
            Return a JSON-like list of objects with: 'doc_id' and 'reason'.
            """,
            expected_output="A list of dictionaries containing 'doc_id' and 'reason' for relevant documents.",
            agent=self.semantic_analyst,
        )

        # Task for Keyword Matcher
        task_keyword = Task(
            description=f"""
            Review the same documents against these TOPICS: {self.topics}.
            
            DOCUMENTS:
            {self.documents}

            Identify documents where the title or description explicitly contains words related to the topics.
            Return a JSON-like list of objects with: 'doc_id' and 'match_type'.
            """,
            expected_output="A list of dictionaries containing 'doc_id' and 'match_type' for relevant documents.",
            agent=self.keyword_matcher,
        )

        # Task for Manager (Final Synthesis)
        task_synthesis = Task(
            description=f"""
            Combine the results from the Semantic Analyst and the Keyword Matcher.
            
            TOPICS: {self.topics}
            
            Rules for final selection:
            1. If either agent finds a document relevant, include it.
            2. Remove duplicates.
            3. Provide a final summary of why each selected document was chosen.
            
            Final Output Format:
            - List of relevant Document IDs: [ID1, ID2, ...]
            - Brief justification for the selection.
            """,
            expected_output="A clean list of unique Document IDs that are relevant to the topics.",
            agent=self.manager,
            context=[task_semantic, task_keyword],  # Ensures manager sees previous work
        )

        return [task_semantic, task_keyword, task_synthesis]

    def run(self):
        self._create_agents()
        tasks = self._create_tasks()

        # Using Hierarchical process allows the manager to delegate and oversee [[39]]
        crew = Crew(
            agents=[self.semantic_analyst, self.keyword_matcher, self.manager],
            tasks=tasks,
            process=Process.hierarchical,
            manager_llm=llm,
            verbose=True,
        )

        result = crew.kickoff()
        return result


# --- Sample Data for Demonstration ---

sample_topics = ["Artificial Intelligence Ethics", "Renewable Energy Storage"]

sample_documents = [
    {
        "id": "AI-101",
        "title": "Bias in Machine Learning Models",
        "description": "A study on how training data affects AI fairness.",
    },
    {
        "id": "ENERGY-202",
        "title": "Lithium-Ion Battery Advances",
        "description": "New methods for storing solar energy efficiently.",
    },
    {
        "id": "HIST-303",
        "title": "The Industrial Revolution",
        "description": "A historical overview of 19th-century manufacturing.",
    },
    {
        "id": "AI-404",
        "title": "Neural Network Architectures",
        "description": "Technical deep dive into transformer models without ethical discussion.",
    },
    {
        "id": "GREEN-505",
        "title": "Wind Turbine Maintenance",
        "description": "Best practices for repairing offshore wind farms.",
    },
]

if __name__ == "__main__":
    filter_crew = DocumentFilterCrew(topics=sample_topics, documents=sample_documents)
    results = filter_crew.run()
    print("\n--- FINAL RELEVANT DOCUMENTS ---")
    print(results.raw)
