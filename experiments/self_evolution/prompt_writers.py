from prompt_distill import meta_prompts as prompts
from writer_context import fit_writer_input


def generate_set(writer, kind, fields, first_call, count):
    # Independent candidates use a single batched analysis and rewrite on this GPU.
    # Explicit call-derived seeds isolate each task from cross-GPU execution order.
    agent = writer
    rt = agent.optim_model
    if kind == "user":
        analysis_sys = prompts.gradient_instruction_writer_system_prompt
        analysis_tpl = prompts.gradient_for_instruction_writer_template
        rewrite_sys = prompts.optimizer_instruction_writer_system_prompt
        rewrite_tpl = prompts.optimizer_instruction_writer_template
        tag = "improved_instruction_prompt"
    else:
        analysis_sys = prompts.gradient_system_writer_system_prompt
        analysis_tpl = prompts.gradient_for_system_writer_template
        rewrite_sys = prompts.optimizer_system_writer_system_prompt
        rewrite_tpl = prompts.optimizer_system_writer_template
        tag = "improved_system_prompt"
    analysis = agent._build_prompt(analysis_sys, analysis_tpl.format(**fields))
    analyze_ids = fit_writer_input(rt.messages(analysis))
    analyzes = rt.complete(
        [analyze_ids] * count, temperature=1, max_tokens=1024, seed=42 + first_call + 1
    )
    jobs = [
        agent._build_prompt(
            rewrite_sys,
            rewrite_tpl.format(
                **fields,
                analysis=agent._clean_response(o.outputs[0].text, "Analysis"),
                question="{question}",
            ),
        )
        for o in analyzes
    ]
    outs = rt.complete(
        [fit_writer_input(rt.messages(m)) for m in jobs],
        temperature=1,
        max_tokens=1024,
        seed=42 + first_call + 2,
    )
    values = []
    for messages, o in zip(jobs, outs, strict=True):
        agent.log_information(
            "Instruction" if kind == "user" else "System", messages, o.outputs[0].text
        )
        values.append(agent._clean_response(o.outputs[0].text, tag))
    return values
