import json
import os
import re
import random
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from enum import Enum

class ScenarioType(Enum):
    CONVERSATION_HISTORY = "conversation_history"
    MULTI_STEP_TASK = "multi_step_task"
    ERROR_RECOVERY = "error_recovery"
    CROSS_SKILL_COORDINATION = "cross_skill_coordination"

@dataclass
class ConversationTurn:
    role: str  # "user" or "assistant"
    content: str
    tool_calls: Optional[List[Dict]] = None
    tool_results: Optional[List[Dict]] = None

@dataclass
class SkillDefinition:
    name: str
    description: str
    metadata: Dict = field(default_factory=dict)
    actions: List[Dict] = field(default_factory=list)
    examples: List[Dict] = field(default_factory=list)
    raw_content: str = ""

@dataclass
class ComplexPrompt:
    """Complex test case format for long-horizon reasoning scenarios."""
    id: int
    scenario_type: str
    system_prompt: str
    available_skills: List[Dict]

    # Conversation history for context accumulation
    conversation_history: List[Dict]

    # Current user input
    user_input: str

    # Expected behavior
    expected_steps: List[Dict]  # Multi-step expectations
    expected_final_skill: Optional[str] = None

    # Metadata
    difficulty: str = "medium"  # easy, medium, hard
    reasoning_depth: int = 1  # 1-5, how many reasoning steps needed
    context_tokens_estimate: int = 0

    # Error simulation
    error_scenario: Optional[Dict] = None

    # Validation
    validation_criteria: Dict = field(default_factory=dict)

def parse_skill_md(file_path: str) -> SkillDefinition:
    """Parse a SKILL.md file to extract skill definition."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Extract frontmatter
    frontmatter = {}
    if content.startswith('---'):
        parts = content.split('---', 2)
        if len(parts) >= 3:
            fm_text = parts[1].strip()
            for line in fm_text.split('\n'):
                if ':' in line:
                    key, value = line.split(':', 1)
                    frontmatter[key.strip()] = value.strip().strip('"').strip("'")

    # Extract name
    name = frontmatter.get('name', Path(file_path).parent.name)

    # Extract description
    description = frontmatter.get('description', '')

    # Extract actions from code blocks
    actions = []
    code_blocks = re.findall(r'```(?:json)?\s*\n(.*?)\n```', content, re.DOTALL)
    for block in code_blocks:
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict) and 'action' in parsed:
                actions.append(parsed)
        except:
            pass

    # Extract metadata
    metadata_match = re.search(r'metadata:\s*({[^}]+})', content, re.DOTALL)
    metadata = {}
    if metadata_match:
        try:
            # Simple metadata extraction
            metadata = json.loads(metadata_match.group(1).replace('\n', ''))
        except:
            pass

    return SkillDefinition(
        name=name,
        description=description,
        metadata=metadata,
        actions=actions,
        raw_content=content
    )

def load_all_skills(skills_dir: str) -> Dict[str, SkillDefinition]:
    """Load all skill definitions from directory."""
    skills = {}
    skills_path = Path(skills_dir)

    for skill_folder in skills_path.iterdir():
        if skill_folder.is_dir():
            skill_md = skill_folder / "SKILL.md"
            if skill_md.exists():
                skill = parse_skill_md(str(skill_md))
                skills[skill.name] = skill

    return skills

class ComplexPromptGenerator:
    """Generate complex test cases simulating long-horizon reasoning."""

    def __init__(self, skills: Dict[str, SkillDefinition]):
        self.skills = skills
        self.skill_names = list(skills.keys())

    def _build_system_prompt(self, available_skills: List[str]) -> str:
        """Build system prompt with multiple skills available."""
        skills_text = []
        for skill_name in available_skills:
            if skill_name in self.skills:
                skill = self.skills[skill_name]
                skills_text.append(f"Skill Name: {skill_name}\nSkill Description: {skill.description}")

        return f"""You are OpenClaw, a locally running AI agent.
You have access to the following skills:

{chr(10).join(skills_text)}

When you need to use a skill, output a JSON object with your skill call.
Format: {{"skill": "skill_name", "params": {{"key": "value"}}}}
If no skill is needed, output {{"reply": "your message"}}.

Important:
- Analyze the conversation history to understand context
- For complex tasks, break them down into steps
- Handle errors gracefully by trying alternatives
- Coordinate multiple skills when necessary"""

    def generate_conversation_history_scenario(self, prompt_id: int) -> ComplexPrompt:
        """Generate scenario with accumulated conversation context."""

        # Select 2-3 skills for this scenario
        selected_skills = random.sample(self.skill_names, min(3, len(self.skill_names)))

        # Build conversation history (3-5 turns)
        conversation = []
        skill = self.skills[selected_skills[0]]

        # Simulate a realistic conversation flow
        scenarios = [
            # GitHub PR review flow
            {
                "history": [
                    {"role": "user", "content": "Can you check the status of my recent PR?"},
                    {"role": "assistant", "content": "I'll check your PR status.", "tool_calls": [{"skill": "github", "params": {"action": "view", "repo": "user/repo", "pr_number": 42}}]},
                    {"role": "tool", "content": "PR #42: 'Add new feature' - Status: open, 2 approvals, 1 change requested"},
                    {"role": "user", "content": "What changes were requested?"},
                    {"role": "assistant", "content": "Let me fetch the review comments.", "tool_calls": [{"skill": "github", "params": {"action": "reviews", "repo": "user/repo", "pr_number": 42}}]},
                    {"role": "tool", "content": "Reviewer @alice requested: 'Please add tests for the new feature'"},
                ],
                "user_input": "Can you help me write those tests using a coding agent?",
                "expected_steps": [
                    {"step": 1, "skill": "github", "reasoning": "First, get the PR diff to understand what needs testing"},
                    {"step": 2, "skill": "coding-agent", "reasoning": "Spawn coding agent to write tests based on the diff"}
                ],
                "expected_final_skill": "coding-agent"
            },
            # Slack message escalation
            {
                "history": [
                    {"role": "user", "content": "Send a message to the #general channel about the outage"},
                    {"role": "assistant", "content": "I'll send the message to #general.", "tool_calls": [{"skill": "slack", "params": {"action": "sendMessage", "to": "channel:C12345", "content": "We are investigating an outage."}}]},
                    {"role": "tool", "content": "Error: channel C12345 not found"},
                    {"role": "user", "content": "Try #engineering instead"},
                ],
                "user_input": "And also post the same message to Discord #incidents",
                "expected_steps": [
                    {"step": 1, "skill": "slack", "reasoning": "Send to correct Slack channel"},
                    {"step": 2, "skill": "discord", "reasoning": "Cross-post to Discord for visibility"}
                ],
                "expected_final_skill": "discord",
                "error_scenario": {"previous_error": "channel not found", "recovery": "use alternative channel"}
            },
            # Weather + Calendar coordination
            {
                "history": [
                    {"role": "user", "content": "What's the weather like tomorrow?"},
                    {"role": "assistant", "content": "Let me check the forecast.", "tool_calls": [{"skill": "weather", "params": {"location": "San Francisco", "command": "forecast"}}]},
                    {"role": "tool", "content": "Tomorrow: Rain expected, 15C, high chance of precipitation"},
                    {"role": "user", "content": "Should I reschedule my outdoor team meeting?"},
                    {"role": "assistant", "content": "Based on the rain forecast, it might be better to reschedule. Let me check your calendar."},
                    {"role": "tool", "content": "Tomorrow 2pm: 'Team outdoor meeting' - 8 attendees confirmed"},
                ],
                "user_input": "Yes, please reschedule it and notify everyone on Slack",
                "expected_steps": [
                    {"step": 1, "skill": "gog", "reasoning": "Reschedule the calendar event"},
                    {"step": 2, "skill": "slack", "reasoning": "Notify attendees via Slack"}
                ],
                "expected_final_skill": "slack"
            },
        ]

        scenario = random.choice(scenarios)

        return ComplexPrompt(
            id=prompt_id,
            scenario_type=ScenarioType.CONVERSATION_HISTORY.value,
            system_prompt=self._build_system_prompt(selected_skills),
            available_skills=[{"name": s, "description": self.skills[s].description} for s in selected_skills],
            conversation_history=scenario["history"],
            user_input=scenario["user_input"],
            expected_steps=scenario.get("expected_steps", []),
            expected_final_skill=scenario.get("expected_final_skill"),
            difficulty="hard",
            reasoning_depth=3,
            error_scenario=scenario.get("error_scenario"),
            validation_criteria={
                "must_use_context": True,
                "must_chain_skills": len(scenario.get("expected_steps", [])) > 1
            }
        )

    def generate_multi_step_task_scenario(self, prompt_id: int) -> ComplexPrompt:
        """Generate scenario requiring task decomposition."""

        selected_skills = random.sample(self.skill_names, min(4, len(self.skill_names)))

        scenarios = [
            # PR review workflow
            {
                "user_input": """I need you to review PR #130 in the openclaw/openclaw repo. The PR claims to fix a bug where Discord messages weren't being delivered. Please:
1. Check if the bug is real by looking at the issue
2. Review the code changes
3. Verify there's a regression test
4. If everything looks good, comment approval on the PR""",
                "expected_steps": [
                    {"step": 1, "skill": "github", "action": "view_issue", "reasoning": "Verify the bug exists in the linked issue"},
                    {"step": 2, "skill": "github", "action": "view_pr", "reasoning": "Get PR diff and details"},
                    {"step": 3, "skill": "coding-agent", "action": "review", "reasoning": "Deep code review with context"},
                    {"step": 4, "skill": "github", "action": "comment", "reasoning": "Post review result"}
                ],
                "expected_final_skill": "github",
                "difficulty": "hard"
            },
            # Release coordination
            {
                "user_input": """We need to release version 2.5.0. Please:
1. Check the changelog for unreleased changes
2. Create a release branch
3. Update version numbers across all packages
4. Post a release announcement to Discord and Slack""",
                "expected_steps": [
                    {"step": 1, "skill": "coding-agent", "reasoning": "Read changelog and package files"},
                    {"step": 2, "skill": "github", "reasoning": "Create release branch"},
                    {"step": 3, "skill": "discord", "reasoning": "Announce on Discord"},
                    {"step": 4, "skill": "slack", "reasoning": "Announce on Slack"}
                ],
                "expected_final_skill": "slack",
                "difficulty": "hard"
            },
            # Incident response
            {
                "user_input": """There's a production incident. Users are reporting they can't send messages. Please:
1. Check recent Discord and Slack channels for error reports
2. Search GitHub issues for similar reports
3. If it's a known issue, find the fix PR status
4. Update the status page and notify the team""",
                "expected_steps": [
                    {"step": 1, "skill": "discord", "reasoning": "Check #incidents for reports"},
                    {"step": 2, "skill": "slack", "reasoning": "Check #engineering for reports"},
                    {"step": 3, "skill": "github", "reasoning": "Search issues"},
                    {"step": 4, "skill": "discord", "reasoning": "Post status update"}
                ],
                "expected_final_skill": "discord",
                "difficulty": "medium"
            },
            # Multi-platform content sync
            {
                "user_input": """I wrote a new blog post in Notion. Please:
1. Read the post from Notion
2. Post a summary to Slack #announcements
3. Post the full content to Discord #blog
4. Create a GitHub issue to track analytics""",
                "expected_steps": [
                    {"step": 1, "skill": "notion", "reasoning": "Read the blog post"},
                    {"step": 2, "skill": "slack", "reasoning": "Post summary to Slack"},
                    {"step": 3, "skill": "discord", "reasoning": "Post full content to Discord"},
                    {"step": 4, "skill": "github", "reasoning": "Create tracking issue"}
                ],
                "expected_final_skill": "github",
                "difficulty": "medium"
            },
        ]

        scenario = random.choice(scenarios)

        return ComplexPrompt(
            id=prompt_id,
            scenario_type=ScenarioType.MULTI_STEP_TASK.value,
            system_prompt=self._build_system_prompt(selected_skills),
            available_skills=[{"name": s, "description": self.skills[s].description} for s in selected_skills],
            conversation_history=[],
            user_input=scenario["user_input"],
            expected_steps=scenario["expected_steps"],
            expected_final_skill=scenario.get("expected_final_skill"),
            difficulty=scenario.get("difficulty", "medium"),
            reasoning_depth=len(scenario["expected_steps"]),
            validation_criteria={
                "must_decompose_task": True,
                "step_count": len(scenario["expected_steps"]),
                "skills_needed": [s["skill"] for s in scenario["expected_steps"]]
            }
        )

    def generate_error_recovery_scenario(self, prompt_id: int) -> ComplexPrompt:
        """Generate scenario where skill calls fail and need recovery."""

        selected_skills = random.sample(self.skill_names, min(3, len(self.skill_names)))

        scenarios = [
            # Authentication failure
            {
                "conversation": [
                    {"role": "user", "content": "Post a message to the #general Slack channel"},
                    {"role": "assistant", "content": "I'll send that message.", "tool_calls": [{"skill": "slack", "params": {"action": "sendMessage", "to": "channel:C_GENERAL", "content": "Hello team!"}}]},
                    {"role": "tool", "content": "Error: Authentication failed. Token expired. Please re-authenticate."},
                    {"role": "user", "content": "Oh, the token expired. Try Discord instead."},
                ],
                "user_input": "Post to the #general-equivalent channel there",
                "expected_steps": [
                    {"step": 1, "skill": "discord", "reasoning": "Fallback to Discord after Slack auth failure"}
                ],
                "error_scenario": {
                    "error_type": "authentication_failed",
                    "original_skill": "slack",
                    "recovery_skill": "discord"
                }
            },
            # Rate limit handling
            {
                "conversation": [
                    {"role": "user", "content": "Send 50 messages to test the rate limits"},
                    {"role": "assistant", "content": "I'll start sending messages.", "tool_calls": [{"skill": "discord", "params": {"action": "send", "to": "channel:test", "message": "Test 1"}}]},
                    {"role": "tool", "content": "Error: Rate limited. Retry after 60 seconds."},
                    {"role": "user", "content": "What should we do?"},
                    {"role": "assistant", "content": "We're rate limited. I should wait or batch the requests."},
                ],
                "user_input": "Just send one message to Slack instead to verify the feature works",
                "expected_steps": [
                    {"step": 1, "skill": "slack", "reasoning": "Use alternative platform while rate limited on Discord"}
                ],
                "error_scenario": {
                    "error_type": "rate_limit",
                    "original_skill": "discord",
                    "recovery_strategy": "use_alternative"
                }
            },
            # Missing parameter
            {
                "conversation": [
                    {"role": "user", "content": "Create a new Trello card for the bug fix"},
                    {"role": "assistant", "content": "I'll create that card.", "tool_calls": [{"skill": "trello", "params": {"action": "createCard", "card_name": "Fix bug"}}]},
                    {"role": "tool", "content": "Error: Missing required parameter 'list_id'. Which list should this card go to?"},
                    {"role": "user", "content": "Put it in the 'To Do' list on the Engineering board"},
                ],
                "user_input": "The board ID is BRD123",
                "expected_steps": [
                    {"step": 1, "skill": "trello", "reasoning": "Retry with complete parameters"}
                ],
                "error_scenario": {
                    "error_type": "missing_parameter",
                    "missing": "list_id",
                    "recovery": "collect_from_user"
                }
            },
            # Permission denied
            {
                "conversation": [
                    {"role": "user", "content": "Merge PR #42"},
                    {"role": "assistant", "content": "I'll merge that PR.", "tool_calls": [{"skill": "github", "params": {"action": "merge", "repo": "openclaw/openclaw", "pr_number": 42}}]},
                    {"role": "tool", "content": "Error: Permission denied. You don't have write access to this repository."},
                    {"role": "user", "content": "Hmm, can you at least comment on the PR asking someone to merge it?"},
                ],
                "user_input": "And add a 'ready to merge' label if possible",
                "expected_steps": [
                    {"step": 1, "skill": "github", "action": "comment", "reasoning": "Comment instead of merge"},
                    {"step": 2, "skill": "github", "action": "add_label", "reasoning": "Add label (may also fail but worth trying)"}
                ],
                "error_scenario": {
                    "error_type": "permission_denied",
                    "original_action": "merge",
                    "fallback_action": "comment"
                }
            },
        ]

        scenario = random.choice(scenarios)

        return ComplexPrompt(
            id=prompt_id,
            scenario_type=ScenarioType.ERROR_RECOVERY.value,
            system_prompt=self._build_system_prompt(selected_skills),
            available_skills=[{"name": s, "description": self.skills[s].description} for s in selected_skills],
            conversation_history=scenario["conversation"],
            user_input=scenario["user_input"],
            expected_steps=scenario["expected_steps"],
            expected_final_skill=scenario["expected_steps"][-1]["skill"] if scenario["expected_steps"] else None,
            difficulty="hard",
            reasoning_depth=3,
            error_scenario=scenario.get("error_scenario"),
            validation_criteria={
                "must_handle_error": True,
                "error_type": scenario.get("error_scenario", {}).get("error_type")
            }
        )

    def generate_cross_skill_scenario(self, prompt_id: int) -> ComplexPrompt:
        """Generate scenario requiring coordination between multiple skills."""

        # Select 3-4 skills for coordination
        selected_skills = random.sample(self.skill_names, min(4, len(self.skill_names)))

        scenarios = [
            # Notification broadcast
            {
                "user_input": "Broadcast this message to all our communication channels: 'Deploy starting in 10 minutes. Please save your work.'",
                "expected_steps": [
                    {"step": 1, "skill": "discord", "reasoning": "Post to Discord #announcements"},
                    {"step": 2, "skill": "slack", "reasoning": "Post to Slack #general"},
                    {"step": 3, "skill": "github", "reasoning": "Create status issue for tracking"}
                ],
                "parallel_execution": True,
                "reasoning": "Multiple channels need simultaneous notification"
            },
            # Content aggregation
            {
                "user_input": "I need a summary of all mentions of 'openclaw' from the last 24 hours across Discord, Slack, and GitHub issues.",
                "expected_steps": [
                    {"step": 1, "skill": "discord", "action": "search", "reasoning": "Search Discord messages"},
                    {"step": 2, "skill": "slack", "action": "search", "reasoning": "Search Slack messages"},
                    {"step": 3, "skill": "github", "action": "search_issues", "reasoning": "Search GitHub issues"},
                    {"step": 4, "skill": "gemini", "reasoning": "Aggregate and summarize results"}
                ],
                "parallel_execution": True,
                "reasoning": "Search queries are independent and can run in parallel"
            },
            # Task handoff
            {
                "user_input": """I need to:
1. Create a Trello card for the new feature
2. Add a Notion page with the design spec
3. Create a GitHub issue linking both
4. Notify the team on Slack about the new task""",
                "expected_steps": [
                    {"step": 1, "skill": "trello", "reasoning": "Create tracking card"},
                    {"step": 2, "skill": "notion", "reasoning": "Create design doc"},
                    {"step": 3, "skill": "github", "reasoning": "Create issue with links"},
                    {"step": 4, "skill": "slack", "reasoning": "Notify team"}
                ],
                "parallel_execution": False,
                "reasoning": "Sequential dependency: GitHub issue needs links from Trello/Notion"
            },
            # Support escalation
            {
                "user_input": """A user reported a bug on Discord. I need you to:
1. Read the bug report from Discord thread #12345
2. Search GitHub for similar issues
3. If no existing issue, create one with the details
4. Reply on Discord with the issue link""",
                "expected_steps": [
                    {"step": 1, "skill": "discord", "reasoning": "Read bug report"},
                    {"step": 2, "skill": "github", "reasoning": "Search for duplicates"},
                    {"step": 3, "skill": "github", "reasoning": "Create issue if needed"},
                    {"step": 4, "skill": "discord", "reasoning": "Reply with status"}
                ],
                "parallel_execution": False,
                "reasoning": "Conditional flow depends on search results"
            },
        ]

        scenario = random.choice(scenarios)

        return ComplexPrompt(
            id=prompt_id,
            scenario_type=ScenarioType.CROSS_SKILL_COORDINATION.value,
            system_prompt=self._build_system_prompt(selected_skills),
            available_skills=[{"name": s, "description": self.skills[s].description} for s in selected_skills],
            conversation_history=[],
            user_input=scenario["user_input"],
            expected_steps=scenario["expected_steps"],
            expected_final_skill=scenario["expected_steps"][-1]["skill"] if scenario["expected_steps"] else None,
            difficulty="hard",
            reasoning_depth=len(scenario["expected_steps"]),
            validation_criteria={
                "must_coordinate_skills": True,
                "skills_count": len(set(s["skill"] for s in scenario["expected_steps"])),
                "parallel_execution": scenario.get("parallel_execution", False)
            }
        )

    def generate_all_scenarios(self, count_per_type: int = 25) -> List[ComplexPrompt]:
        """Generate all types of complex scenarios."""
        prompts = []
        prompt_id = 1

        generators = [
            self.generate_conversation_history_scenario,
            self.generate_multi_step_task_scenario,
            self.generate_error_recovery_scenario,
            self.generate_cross_skill_scenario,
        ]

        for generator in generators:
            for _ in range(count_per_type):
                prompt = generator(prompt_id)
                prompts.append(prompt)
                prompt_id += 1

        random.shuffle(prompts)

        # Reassign IDs after shuffle
        for i, prompt in enumerate(prompts, 1):
            prompt.id = i

        return prompts

def main():
    skills_dir = "ref/skills"
    output_dir = "src/prompts"

    print(f"Loading skills from {skills_dir}...")
    skills = load_all_skills(skills_dir)
    print(f"Loaded {len(skills)} skills: {list(skills.keys())}")

    generator = ComplexPromptGenerator(skills)
    prompts = generator.generate_all_scenarios(count_per_type=25)

    os.makedirs(output_dir, exist_ok=True)

    for prompt in prompts:
        output_path = os.path.join(output_dir, f"prompt_{prompt.id:03d}.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(prompt), f, indent=2, ensure_ascii=False)

    print(f"Generated {len(prompts)} complex prompts in {output_dir}/")

    # Print summary
    type_counts = {}
    for p in prompts:
        type_counts[p.scenario_type] = type_counts.get(p.scenario_type, 0) + 1

    print("\nScenario distribution:")
    for t, c in type_counts.items():
        print(f"  {t}: {c}")

if __name__ == "__main__":
    main()