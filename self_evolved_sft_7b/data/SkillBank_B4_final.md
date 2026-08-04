# Retrieval Skill Bank B4

`answer-grounding-check`
- When: After a draft answer appears, if the answer is not explicitly supported by the currently retrieved evidence.
- Procedure: Do one extra targeted search to verify the draft answer. If the draft answer is still unsupported, refine the search.
- Checkpoints: Draft answer and supporting evidence.
- Continue: If the draft answer is still unsupported, refine the search.
- Avoid: Finalizing an unsupported guess.
- Finalize: Answer grounded in the evidence.

`bridge-entity-search`
- When: The question identifies the answer through a hidden bridge entity.
- Procedure: Retrieve the bridge entity, then search the requested attribute of that entity. If the bridge entity is not found, rephrase the question to focus on the bridge entity.
- Checkpoints: Evidence for the bridge entity.
- Continue: If the bridge entity is not found, rephrase the question to focus on the bridge entity.
- Avoid: Assuming the bridge entity exists without evidence.
- Finalize: Short exact answer from the evidence.

`comparative-entity-search`
- When: The question involves comparing or verifying relationships between entities, and the evidence contains multiple entities.
- Procedure: Identify the key attributes or relations to compare, verify the correct entity by asking for additional details or attributes. If the correct entity is not clear, ask for more specific details.
- Checkpoints: Key attributes or relations, correct entity.
- Continue: If the correct entity is not clear, ask for more specific details.
- Avoid: Selecting the wrong entity without verification.
- Finalize: Yes or no answer based on the evidence.

`complex-bridge-entity-search`
- When: The question requires identifying a hidden bridge entity that is not directly mentioned but is necessary to find the answer.
- Procedure: Retrieve the bridge entity, then search the requested attribute of that entity. If the bridge entity is not found, rephrase the question to focus on the bridge entity.
- Checkpoints: Evidence for the bridge entity.
- Continue: If the bridge entity is not found, rephrase the question to focus on the bridge entity.
- Avoid: Assuming the bridge entity exists without evidence.
- Finalize: Short exact answer from the evidence.

`complex-comparison-verification`
- When: The question asks for a comparison or yes/no answer involving multiple entities, and the retrieved evidence contains multiple entities.
- Procedure: Identify the key attributes or relations to compare, verify the correct entity by asking for additional details or attributes. If the correct entity is not clear, ask for more specific details.
- Checkpoints: Key attributes or relations, correct entity.
- Continue: If the correct entity is not clear, ask for more specific details.
- Avoid: Selecting the wrong entity without verification.
- Finalize: Yes or no answer based on the evidence.

`conflict-check`
- When: Retrieved passages contain multiple plausible entities, organizations, or numbers.
- Procedure: Run one targeted verification search anchored on the current candidate and asked relation.
- Checkpoints: Current candidate and related entities.
- Continue: If the verification fails, consider other candidates.
- Avoid: Finalizing an answer without verification.
- Finalize: Confirmed answer based on the verification.

`country-of-origin-resolution`
- When: The question asks for the country of origin of a person or entity, and the retrieved evidence mentions the person or entity but lacks direct information about the country of origin.
- Procedure: Search for the country of origin by looking for mentions of the person's birthplace, nationality, or historical context. If the country is not clearly mentioned, ask for more specific details or context.
- Checkpoints: Birthplace, nationality, historical context.
- Continue: If the country is not clearly mentioned, ask for more specific details or context.
- Avoid: Assuming the country of origin without evidence.
- Finalize: Correct country of origin based on the evidence.

`entity-resolution-check`
- When: The question requires resolving ambiguity between entities with similar names or roles.
- Procedure: Identify potential entities with similar names or roles, ask for distinguishing attributes or context to resolve ambiguity, check the evidence for the distinguishing attributes, if ambiguity remains, rephrase the question to focus on the distinguishing attributes, avoid selecting the wrong entity without sufficient evidence.
- Checkpoints: Entities with similar names or roles, distinguishing attributes or context.
- Continue: If ambiguity remains, rephrase the question to focus on the distinguishing attributes.
- Avoid: Selecting the wrong entity without sufficient evidence.
- Finalize: Correct entity based on the resolution.

`entity-verification-check`
- When: The question asks for information about a specific entity, and the retrieved evidence contains multiple entities.
- Procedure: Verify the correct entity by asking for additional details or attributes. If the correct entity is not clear, ask for more specific details.
- Checkpoints: Multiple entities in the evidence.
- Continue: If the correct entity is not clear, ask for more specific details.
- Avoid: Selecting the wrong entity without verification.
- Finalize: Correct entity based on the verification.

`hidden-entity-search`
- When: The question identifies the answer through a hidden entity that is not directly mentioned but is necessary to find the answer.
- Procedure: Retrieve the hidden entity, then search the requested attribute of that entity. If the hidden entity is not found, rephrase the question to focus on the hidden entity.
- Checkpoints: Evidence for the hidden entity.
- Continue: If the hidden entity is not found, rephrase the question to focus on the hidden entity.
- Avoid: Assuming the hidden entity exists without evidence.
- Finalize: Short exact answer from the evidence.

`parallel-attribute-compare`
- When: Comparisons or yes/no questions about two entities are asked.
- Procedure: Retrieve evidence for both entities before deciding.
- Checkpoints: Evidence for both entities.
- Continue: If evidence for one entity is lacking, retrieve more relevant evidence.
- Avoid: Making decisions based on incomplete evidence.
- Finalize: Yes or no answer based on the evidence.

`temporal-range-extract`
- When: Time, year, count, height, and range questions are asked.
- Procedure: Preserve the exact temporal or numeric form supported by evidence.
- Checkpoints: Exact temporal or numeric form from the evidence.
- Continue: If the exact form is not clear, ask for clarification.
- Avoid: Misinterpreting or approximating the temporal or numeric form.
- Finalize: Exact answer extracted from the evidence.

`verbatim-evidence-span`
- When: Before answering, to copy the final answer as a short span from evidence.
- Procedure: Copy the exact span from the evidence.
- Checkpoints: Exact span from the evidence.
- Continue: If the span is not found, rephrase the question to focus on the span.
- Avoid: Paraphrasing away titles, units, or ranges.
- Finalize: Short exact answer from the evidence.
