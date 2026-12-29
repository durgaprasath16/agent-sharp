"""Workflow automation, persistent memory, and task/idea board tools."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.config import Settings
from app.storage import Storage
from app.tools.registry import ToolRegistry


def register_workflow_tools(
    registry: ToolRegistry, storage: Storage, settings: Optional[Settings] = None
) -> None:
    def _shell_allowed() -> bool:
        return bool(settings and settings.enable_shell)

    def save_memory(key: str, value: str, category: str = "general") -> Dict[str, Any]:
        if not key.strip():
            return {"ok": False, "error": "Memory key cannot be empty."}
        rec = storage.save_memory(key.strip(), value.strip(), category.strip() or "general")
        return {
            "ok": True,
            "memory": rec,
            "summary": f"Saved memory '{rec['key']}' under category '{rec['category']}'.",
        }

    def recall_memory(query: str = "") -> Dict[str, Any]:
        items = storage.recall_memory(query)
        return {
            "ok": True,
            "count": len(items),
            "memories": items,
            "summary": f"Recalled {len(items)} saved memory item(s)" + (f" matching '{query}'." if query else "."),
        }

    def manage_tasks(
        action: str = "list",
        title: Optional[str] = None,
        task_id: Optional[str] = None,
        category: str = "general",
        priority: str = "medium",
        status: Optional[str] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        act = action.lower().strip()
        if act == "create":
            if not title or not title.strip():
                return {"ok": False, "error": "Task title is required for action='create'."}
            task = storage.create_task(title=title.strip(), category=category, priority=priority, notes=notes)
            return {
                "ok": True,
                "task": task,
                "summary": f"Created task '{task['title']}' [{task['category']} / {task['priority']}] ({task['id']}).",
            }
        if act == "list":
            tasks = storage.list_tasks(status=status)
            return {
                "ok": True,
                "count": len(tasks),
                "tasks": tasks,
                "summary": f"Found {len(tasks)} task(s) on your board.",
            }
        if act in ("complete", "update"):
            if not task_id:
                return {"ok": False, "error": "task_id is required to update or complete a task."}
            target_status = "done" if act == "complete" else status
            updated = storage.update_task(
                task_id=task_id,
                status=target_status,
                title=title,
                priority=priority if act == "update" else None,
                notes=notes if notes else None,
            )
            if not updated:
                return {"ok": False, "error": f"Task not found: {task_id}"}
            return {
                "ok": True,
                "task": updated,
                "summary": f"Updated task '{updated['title']}' -> status: {updated['status']}.",
            }
        if act == "delete":
            if not task_id:
                return {"ok": False, "error": "task_id is required to delete a task."}
            deleted = storage.delete_task(task_id)
            return {
                "ok": deleted,
                "summary": f"Deleted task {task_id}." if deleted else f"Task not found: {task_id}",
            }
        return {"ok": False, "error": f"Unsupported task action: '{action}'."}

    def save_workflow(
        name: str,
        description: str,
        steps: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not name.strip():
            return {"ok": False, "error": "Workflow name is required."}
        if not steps:
            return {"ok": False, "error": "Workflow must include at least one step."}
        for step in steps:
            if step.get("tool") == "run_shell" and not _shell_allowed():
                return {
                    "ok": False,
                    "error": "Workflow step 'run_shell' is disabled by default. Set FORGEPILOT_ENABLE_SHELL=true to opt in.",
                }
        wf = storage.save_workflow(name.strip(), description.strip(), steps)
        return {
            "ok": True,
            "workflow": wf,
            "summary": f"Saved workflow '{wf['name']}' with {len(wf['steps'])} automated step(s) ({wf['id']}).",
        }

    def list_workflows() -> Dict[str, Any]:
        wfs = storage.list_workflows()
        return {
            "ok": True,
            "count": len(wfs),
            "workflows": wfs,
            "summary": f"{len(wfs)} saved workflow(s): " + ", ".join(w["name"] for w in wfs),
        }

    async def run_workflow(workflow_id_or_name: str) -> Dict[str, Any]:
        wf = storage.get_workflow(workflow_id_or_name)
        if not wf:
            return {"ok": False, "error": f"Workflow not found: '{workflow_id_or_name}'."}

        step_results: List[Dict[str, Any]] = []
        outputs: List[str] = []
        all_ok = True

        for idx, step in enumerate(wf["steps"], 1):
            tool_name = step.get("tool")
            tool_args = step.get("arguments", {})
            if not tool_name or tool_name == "run_workflow":
                step_results.append({"step": idx, "tool": tool_name, "ok": False, "error": "Invalid workflow step tool."})
                all_ok = False
                break
            if tool_name == "run_shell" and not _shell_allowed():
                err = "Shell execution is disabled by default. Set FORGEPILOT_ENABLE_SHELL=true to opt in."
                step_results.append({"step": idx, "tool": tool_name, "ok": False, "error": err})
                all_ok = False
                break
            res = await registry.execute(tool_name, tool_args)
            step_results.append({"step": idx, "tool": tool_name, "arguments": tool_args, "result": res})
            if res.get("output_path"):
                outputs.append(res["output_path"])
            if not res.get("ok"):
                all_ok = False
                break

        return {
            "ok": all_ok,
            "workflow_name": wf["name"],
            "steps_executed": len(step_results),
            "outputs": outputs,
            "step_results": step_results,
            "summary": (
                f"Workflow '{wf['name']}' completed {len(step_results)}/{len(wf['steps'])} step(s). "
                + (f"Generated: {', '.join(outputs)}" if outputs else "")
            ),
        }

    registry.register(
        name="save_memory",
        description="Save a persistent note, preference, brand style rule, or project fact across sessions.",
        category="workflow",
        parameters={
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Short unique memory key (e.g. brand_style, tech_stack)."},
                "value": {"type": "string", "description": "Information to remember."},
                "category": {"type": "string", "description": "Optional category (preferences, dev, content, general)."},
            },
            "required": ["key", "value"],
        },
        handler=save_memory,
    )
    registry.register(
        name="recall_memory",
        description="Search or list all saved persistent memory items.",
        category="workflow",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional filter keyword (leave empty to recall all)."},
            },
        },
        handler=recall_memory,
    )
    registry.register(
        name="manage_tasks",
        description="Create, list, update, complete, or delete tasks on the developer & content creator task board.",
        category="workflow",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create", "list", "update", "complete", "delete"],
                    "description": "Board operation to perform.",
                },
                "title": {"type": "string", "description": "Task title (required for create)."},
                "task_id": {"type": "string", "description": "Task ID (required for update/complete/delete)."},
                "category": {"type": "string", "description": "Category such as dev, editing, content, general."},
                "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                "status": {"type": "string", "enum": ["todo", "in_progress", "done"]},
                "notes": {"type": "string", "description": "Optional task details."},
            },
            "required": ["action"],
        },
        handler=manage_tasks,
    )
    registry.register(
        name="save_workflow",
        description="Save a reusable multi-step automation pipeline composed of ForgePilot tool steps.",
        category="workflow",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Unique workflow name."},
                "description": {"type": "string", "description": "What this automation pipeline produces."},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "string"},
                            "arguments": {"type": "object"},
                        },
                        "required": ["tool"],
                    },
                    "description": "Ordered list of {tool, arguments} steps.",
                },
            },
            "required": ["name", "description", "steps"],
        },
        handler=save_workflow,
    )
    registry.register(
        name="list_workflows",
        description="List all saved multi-step automation workflows.",
        category="workflow",
        parameters={"type": "object", "properties": {}},
        handler=list_workflows,
    )
    registry.register(
        name="run_workflow",
        description="Execute a saved multi-step automation workflow by ID or name.",
        category="workflow",
        parameters={
            "type": "object",
            "properties": {
                "workflow_id_or_name": {"type": "string", "description": "Workflow ID or exact name."},
            },
            "required": ["workflow_id_or_name"],
        },
        handler=run_workflow,
    )
