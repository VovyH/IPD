"""Optimizer calls and task-level prompt search; no model loading or gradients."""

import re

from .constants import S0, SOURCES, U0
from .meta_prompts import (
    gradient_for_instruction_writer_template,
    gradient_for_system_writer_template,
    gradient_instruction_writer_system_prompt,
    gradient_system_writer_system_prompt,
    optimizer_instruction_writer_system_prompt,
    optimizer_instruction_writer_template,
    optimizer_system_writer_system_prompt,
    optimizer_system_writer_template,
)


class OptimizationModel:
    def __init__(self, runtime, logger):
        self.optim_model = runtime
        self.logger = logger

    def log_information(self, phase: str, prompt: list, response: str) -> None:
        self.logger.info(f"--------- \t Optimize {phase} Prompt\t ---------")
        total_prompt = ""
        for role_content in prompt:
            total_prompt += f"{role_content['role']}\n{role_content['content']}\n"

        self.logger.info(f"{total_prompt}\n{'-' * 80}\n{response}")

    def _clean_response(self, optim_response, tag_name):
        pattern = rf"<{tag_name}>(.*?)</{tag_name}>"
        matches = re.findall(pattern=pattern, string=optim_response, flags=re.DOTALL)
        for i, m in enumerate(matches):
            matches[i] = m.strip()
        if not matches:
            if tag_name == "Analysis":
                return optim_response.strip()
            return "N/A : Format wrong"  # response format wrong

        return matches[0]

    def _generate_analysis(self, agent_system_prompt, template: str, **kwargs) -> str:
        analysis_prompt = template.format(**kwargs)
        prompt = self._build_prompt(agent_system_prompt, analysis_prompt)
        response = self.optim_model.generate(prompt)
        analysis = self._clean_response(response, tag_name="Analysis")
        return analysis

    def _optimize_instruction(
        self,
        agent_system_prompt: str,
        template: str,
        tag_name="improved_instruction_prompt",
        **kwargs,
    ) -> str:
        optimize_prompt = template.format(**kwargs)
        prompt = self._build_prompt(agent_system_prompt, optimize_prompt)
        response = self.optim_model.generate(prompt)
        improved_instruction = self._clean_response(response, tag_name=tag_name)
        self.log_information("Instruction", prompt, response)
        return improved_instruction

    def instruction_writer_agent(
        self, system_prompt: str, instruction: str, examples_string: str
    ) -> str:
        analysis = self._generate_analysis(
            gradient_instruction_writer_system_prompt,
            gradient_for_instruction_writer_template,
            system_prompt=system_prompt,
            instruction=instruction,
            examples=examples_string,
        )

        return self._optimize_instruction(
            optimizer_instruction_writer_system_prompt,
            optimizer_instruction_writer_template,
            system_prompt=system_prompt,
            instruction=instruction,
            examples=examples_string,
            analysis=analysis,
            question="{question}",
        )

    def _optimize_system_prompt(
        self, agent_system_prompt, template: str, **kwargs
    ) -> str:
        optimize_prompt = template.format(**kwargs)
        prompt = self._build_prompt(agent_system_prompt, optimize_prompt)
        response = self.optim_model.generate(prompt)
        updated_system_prompt = self._clean_response(
            response, tag_name="improved_system_prompt"
        )
        self.log_information("System", prompt, response)
        return updated_system_prompt

    def system_writer_agent(
        self, current_system_prompt: str, example_strings: str
    ) -> str:
        analysis = self._generate_analysis(
            gradient_system_writer_system_prompt,
            gradient_for_system_writer_template,
            system_prompt=current_system_prompt,
            examples=example_strings,
        )
        return self._optimize_system_prompt(
            optimizer_system_writer_system_prompt,
            optimizer_system_writer_template,
            system_prompt=current_system_prompt,
            analysis=analysis,
        )

    def _build_prompt(self, system_prompt, user_prompt):
        if system_prompt is None:
            return [{"role": "user", "content": user_prompt}]

        else:
            prompt = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            return prompt


class PromptSearch:
    """Generate U per source task and S shared across source tasks.

    Feedback is sampled once for each search, then reused by every candidate.
    The supplied evaluator owns the current student; this class never updates it.
    """

    def __init__(self, writer, evaluate, train, rng, args, emit):
        self.writer = writer
        self.evaluate = evaluate
        self.train = train
        self.rng = rng
        self.args = args
        self.emit = emit

    def wrong_string(self, wrong, system, user, n):
        sample = self.rng.sample(wrong, min(n, len(wrong)))
        return "\n".join(
            f"<Example>\nSystem prompt:\n{system}\n\nUser prompt:\n{user.replace('{question}', e['question'])}\n\nResponse:\n{e['response']}\n\nPrediction:\n{e['prediction']}\n\nThe correct label is :\n{e['label']}\n</Example>"
            for e in sample
        )

    def search_users(self, round_id):
        users, logs = {}, {}
        for task in SOURCES:
            original = self.evaluate(self.train[task], S0, U0)
            candidates = [{"prompt": U0, "score": original["accuracy"], "valid": True}]
            examples = self.wrong_string(
                original["wrong"], S0, U0, self.args.user_error_examples
            )
            for k in range(self.args.user_candidates):
                u = self.writer.instruction_writer_agent(
                    system_prompt=S0, instruction=U0, examples_string=examples
                )
                valid = "{question}" in u and "N/A : Format wrong" not in u
                score = (
                    self.evaluate(self.train[task], S0, u)["accuracy"] if valid else -1
                )
                candidates.append({"prompt": u, "score": score, "valid": valid})
                self.emit(
                    "user_candidate",
                    round=round_id,
                    task=task,
                    candidate=k,
                    score=score,
                )
            best = max(candidates, key=lambda x: x["score"])
            users[task], logs[task] = best["prompt"], candidates
        return users, logs

    def search_systems(self, users, round_id):
        strings = []
        for task in SOURCES:
            result = self.evaluate(self.train[task], S0, users[task])
            strings.append(
                self.wrong_string(
                    result["wrong"], S0, users[task], self.args.system_error_examples
                )
            )
        self.rng.shuffle(strings)
        candidates = [S0]
        for k in range(self.args.system_candidates):
            s = self.writer.system_writer_agent(S0, "\n".join(strings))
            valid = bool(s.strip()) and "N/A : Format wrong" not in s
            if valid and s not in candidates:
                candidates.append(s)
            self.emit(
                "system_candidate",
                round=round_id,
                candidate=k,
                valid=valid,
                chars=len(s),
            )
        return candidates
