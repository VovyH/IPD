"""Batch independent writer proposals and greedy evaluations at each search stage."""

import json
from collections import deque

from src.language_model import meta_prompts as prompts
from src.methods.metaspo.metaspo import MetaSPO, BilevelNodes, Node
from writer_context import fit_writer_input


def activate(root):
    def event(name, **detail):
        with (root / "progress.jsonl").open("a") as f:
            print(json.dumps({"stage": name, **detail}), file=f)

    def generate(writer, messages):
        model = writer.optim_model
        inputs = []
        for message in messages:
            text = model.tokenizer.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = model.tokenizer.encode(text, add_special_tokens=False)
            inputs.append(
                {"prompt_token_ids": fit_writer_input(ids)}
                if len(ids) > 15360
                else text
            )
        return model.postprocess_output(
            model.model.generate(inputs, model.params, use_tqdm=False)
        )

    def propose(writer, inputs, kind):
        is_user = kind == "user"
        if is_user:
            analysis_system, analysis_template = (
                prompts.gradient_instruction_writer_system_prompt,
                prompts.gradient_for_instruction_writer_template,
            )
            rewrite_system, rewrite_template = (
                prompts.optimizer_instruction_writer_system_prompt,
                prompts.optimizer_instruction_writer_template,
            )
            tag = "improved_instruction_prompt"
        else:
            analysis_system, analysis_template = (
                prompts.gradient_system_writer_system_prompt,
                prompts.gradient_for_system_writer_template,
            )
            rewrite_system, rewrite_template = (
                prompts.optimizer_system_writer_system_prompt,
                prompts.optimizer_system_writer_template,
            )
            tag = "improved_system_prompt"
        parts = [
            writer._build_prompt(analysis_system, analysis_template.format(**x))
            for x in inputs
        ]
        analyses = generate(writer, parts)
        rewrites = []
        for x, analysis in zip(inputs, analyses, strict=True):
            fields = dict(
                x,
                analysis=writer._clean_response(analysis, "Analysis"),
                question="{question}",
            )
            rewrites.append(
                writer._build_prompt(rewrite_system, rewrite_template.format(**fields))
            )
        accepted = [None] * len(inputs)
        pending = list(range(len(inputs)))
        for attempt in range(1, 4):
            responses = generate(writer, [rewrites[j] for j in pending])
            retry = []
            for j, response in zip(pending, responses, strict=True):
                writer.log_information(kind, rewrites[j], response)
                value = writer._clean_response(response, tag)
                if not value or value.startswith("N/A"):
                    retry.append(j)
                    event("malformed", kind=kind, slot=j, attempt=attempt)
                else:
                    if is_user and "{question}" not in value:
                        value += "\n<Question>{question}</Question>"
                    accepted[j] = value
            pending = retry
            if not pending:
                break
        return accepted

    def evaluate_nodes(search, nodes):
        base = search.base_model
        for start in range(0, len(nodes), 4):
            group = nodes[start : start + 4]
            batches = [
                base._build_forward_prompts_completion(
                    n.task.train_data["question"],
                    user_prompt=n.instruction,
                    system_prompt=n.system_prompt,
                )
                for n in group
            ]
            forward = base._batch_forward_func
            answers = forward([m for batch in batches for m in batch])
            assert len(answers) == sum(map(len, batches))
            offsets = 0
            replay = deque()
            for b in batches:
                replay.append((b, answers[offsets : offsets + len(b)]))
                offsets += len(b)

            def scored(messages):
                expected, out = replay.popleft()
                assert expected == messages
                return out

            base._batch_forward_func = scored
            try:
                for n in group:
                    search.evaluate_node(node=n, split="train")
                assert not replay
            finally:
                base._batch_forward_func = forward

    def inner(self, optimize, beam, history):
        event("inner")
        slots = [
            nodes for nodes in beam.node_list for _ in range(self.num_user_candidate)
        ]
        arguments = [
            dict(
                system_prompt=b[0].system_prompt,
                instruction=b[0].instruction,
                examples=b[0].get_example_string(),
            )
            for b in slots
        ]
        proposals = propose(self.optim_model, arguments, "user")
        new = []
        for b, text in zip(slots, proposals, strict=True):
            if text is not None:
                node = Node(b[0].system_prompt, text, parent=b[0])
                b.append(node)
                new.append(node)
        evaluate_nodes(self, new)
        beam.sort_nodes()
        beam.cut_nodes_with_beam()
        history.append(beam.export_node_list)
        return beam

    def outer(self, optimize, beam, history):
        args = [
            dict(
                system_prompt=beam.system_prompt,
                examples=beam.build_example_strings_for_meta_train_set(),
            )
            for _ in range(self.num_system_candidate)
        ]
        proposals = propose(self.optim_model, args, "system")
        candidates = [
            BilevelNodes(
                [
                    [Node(text, n.instruction, parent=n) for n in group]
                    for group in beam.node_list
                ],
                beam.user_top_k,
            )
            for text in proposals
            if text is not None
        ]
        for k, c in enumerate(candidates, 1):
            evaluate_nodes(self, c.total_nodes)
            if c.meta_score > beam.meta_score:
                c.sort_nodes()
                beam = c
            event(
                "outer_candidate",
                candidate=k,
                score=c.meta_score,
                retained=beam.meta_score,
            )
        history.append(beam.export_node_list)
        event("round_complete", score=beam.meta_score, system=beam.system_prompt)
        return beam

    MetaSPO.inner_loop = inner
    MetaSPO.outer_loop = outer
