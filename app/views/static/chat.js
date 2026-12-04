const $ = (selector) => document.querySelector(selector);
const form = $("#chat-form");
const questionInput = $("#question");
const historyList = $("#conversation-list");
const messages = $("#messages");
const conversation = $("#chat-scroll");
const chatView = $("#chat-view");
const memoryView = $("#memory-view");
const chatError = $("#chat-error");
const waiting = $("#waiting");
const memoryFeedback = $("#memory-feedback");
const newButton = $("#new-conversation");
const memoryButton = $("#open-memory");
const memoryCountBadge = $("#memory-count");
const documentInput = $("#document-file");
const memoryFileInput = $("#memory-file");
const modeHint = $("#mode-hint");

const MODE_HINTS = {
    auto: "Tự chọn tra tài liệu hoặc chat thường",
    grounded: "Trả lời dựa trên tài liệu đã lưu",
    normal: "Trò chuyện tự do",
};

let conversations = [];
let active = null;
let attachments = [];
let answerMode = "auto";
let busy = false;

function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined && text !== null && text !== "") {
        node.textContent = text;
    }
    if (className) {
        node.className = className;
    }
    return node;
}

function autoResizeInput() {
    questionInput.style.height = "auto";
    questionInput.style.height = `${Math.min(questionInput.scrollHeight, 192)}px`;
}

function setMode(mode) {
    answerMode = Object.hasOwn(MODE_HINTS, mode) ? mode : "auto";
    for (const button of document.querySelectorAll(".mode-option")) {
        button.setAttribute("aria-pressed", String(button.dataset.mode === answerMode));
    }
    modeHint.textContent = MODE_HINTS[answerMode];
}

function fileCard(file, remove) {
    const card = element("div", "", "file-card");
    const extension = file.filename.split(".").pop().toUpperCase();
    card.append(element("span", extension, "file-type"));
    const name = element(file.document_id && !remove ? "a" : "span", file.filename, "file-name");
    if (name.tagName === "A") {
        name.href = `/api/attachments/${file.document_id}`;
    }
    card.append(name);
    if (remove) {
        const button = element("button", "×", "remove-file");
        button.type = "button";
        button.setAttribute("aria-label", `Bỏ tệp ${file.filename}`);
        button.addEventListener("click", remove);
        card.append(button);
    }
    return card;
}

function renderInlineMarkdown(text) {
    const fragment = document.createDocumentFragment();
    const tokenPattern = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
    let lastIndex = 0;

    for (const match of text.matchAll(tokenPattern)) {
        if (match.index > lastIndex) {
            fragment.append(document.createTextNode(text.slice(lastIndex, match.index)));
        }
        const token = match[0];
        if (token.startsWith("`") && token.endsWith("`")) {
            fragment.append(element("code", token.slice(1, -1)));
        } else if (token.startsWith("**") && token.endsWith("**")) {
            fragment.append(element("strong", token.slice(2, -2)));
        } else if (token.startsWith("*") && token.endsWith("*")) {
            fragment.append(element("em", token.slice(1, -1)));
        }
        lastIndex = match.index + token.length;
    }

    if (lastIndex < text.length) {
        fragment.append(document.createTextNode(text.slice(lastIndex)));
    }
    return fragment;
}

function isTableRow(line) {
    return /^\|.*\|$/.test(line.trim());
}

function isTableSeparator(line) {
    return /^\|(?:\s*:?-+:?\s*\|)+$/.test(line.trim());
}

function splitTableCells(line) {
    return line.trim().slice(1, -1).split("|").map((cell) => cell.trim());
}

function renderMarkdown(text) {
    const container = element("div", "", "message-body");
    const lines = text.replace(/\r\n/g, "\n").split("\n");
    let i = 0;

    while (i < lines.length) {
        const line = lines[i];
        const trimmed = line.trim();

        if (!trimmed) {
            i += 1;
            continue;
        }

        if (trimmed.startsWith("```")) {
            const codeLines = [];
            i += 1;
            while (i < lines.length && !lines[i].trim().startsWith("```")) {
                codeLines.push(lines[i]);
                i += 1;
            }
            i += 1;
            const pre = element("pre", "", "md-code");
            pre.append(element("code", codeLines.join("\n")));
            container.append(pre);
            continue;
        }

        const headingMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
        if (headingMatch) {
            const heading = element(headingMatch[1].length <= 2 ? "h4" : "h5");
            heading.append(renderInlineMarkdown(headingMatch[2]));
            container.append(heading);
            i += 1;
            continue;
        }

        if (isTableRow(trimmed) && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
            const wrap = element("div", "", "table-wrap");
            const table = element("table");
            const thead = element("thead");
            const headRow = element("tr");
            for (const cell of splitTableCells(trimmed)) {
                const th = element("th");
                th.append(renderInlineMarkdown(cell));
                headRow.append(th);
            }
            thead.append(headRow);
            table.append(thead);

            const tbody = element("tbody");
            i += 2;
            while (i < lines.length && isTableRow(lines[i].trim())) {
                const tr = element("tr");
                for (const cell of splitTableCells(lines[i].trim())) {
                    const td = element("td");
                    td.append(renderInlineMarkdown(cell));
                    tr.append(td);
                }
                tbody.append(tr);
                i += 1;
            }
            table.append(tbody);
            wrap.append(table);
            container.append(wrap);
            continue;
        }

        if (/^[-*+]\s+/.test(trimmed)) {
            const ul = element("ul");
            while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
                const li = element("li");
                li.append(renderInlineMarkdown(lines[i].trim().replace(/^[-*+]\s+/, "")));
                ul.append(li);
                i += 1;
            }
            container.append(ul);
            continue;
        }

        if (/^\d+[.)]\s+/.test(trimmed)) {
            const ol = element("ol");
            while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
                const li = element("li");
                li.append(renderInlineMarkdown(lines[i].trim().replace(/^\d+[.)]\s+/, "")));
                ol.append(li);
                i += 1;
            }
            container.append(ol);
            continue;
        }

        const paraLines = [];
        while (
            i < lines.length &&
            lines[i].trim() &&
            !lines[i].trim().startsWith("```") &&
            !/^#{1,6}\s+/.test(lines[i].trim()) &&
            !/^[-*+]\s+/.test(lines[i].trim()) &&
            !/^\d+[.)]\s+/.test(lines[i].trim()) &&
            !(isTableRow(lines[i].trim()) && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
        ) {
            paraLines.push(lines[i]);
            i += 1;
        }
        const p = element("p");
        paraLines.forEach((pLine, index) => {
            if (index > 0) {
                p.append(document.createElement("br"));
            }
            p.append(renderInlineMarkdown(pLine));
        });
        container.append(p);
    }

    return container;
}

function renderReadDocument(doc) {
    const details = element("details", "", "read-document");
    details.open = true;
    details.append(element("summary", doc.filename));
    if (doc.review_reason) {
        details.append(element("p", doc.review_reason, "memory-meta"));
    }
    for (const [index, section] of doc.sections.entries()) {
        const text = element("pre", section.text, "document-text");
        text.tabIndex = 0;
        if (section.page === null) {
            details.append(text);
        } else {
            const page = element("details", "", "document-page");
            page.open = index === 0;
            page.append(element("summary", `Trang ${section.page}`), text);
            details.append(page);
        }
    }
    return details;
}

const ROUTE_LABELS = {
    grounded: "Đã tra tài liệu",
    normal: "Chat thường",
};

function appendMessage(role, content, files = [], readDocuments = [], route = null) {
    const message = element("article", "", `message message--${role}`);
    if (role === "assistant") {
        const header = element("div", "", "message-header");
        const author = element("div", "", "message-author");
        author.append(element("span", "AI", "avatar-ai"), element("span", "Trợ lý"));
        header.append(author);
        if (route && ROUTE_LABELS[route]) {
            author.append(element("span", ROUTE_LABELS[route], `route-badge route-badge--${route}`));
        }

        if (content) {
            const copy = element("button", "Sao chép", "copy-button");
            copy.type = "button";
            copy.addEventListener("click", async () => {
                try {
                    await navigator.clipboard.writeText(content);
                    copy.textContent = "Đã chép";
                    copy.classList.add("copied");
                    setTimeout(() => {
                        copy.textContent = "Sao chép";
                        copy.classList.remove("copied");
                    }, 1500);
                } catch {
                    copy.textContent = "Lỗi sao chép";
                }
            });
            header.append(copy);
        }
        message.append(header);
    }

    if (files.length) {
        const cards = element("div", "", "file-list");
        cards.append(...files.map((file) => fileCard(file)));
        message.append(cards);
    }

    if (content) {
        if (role === "assistant") {
            message.append(renderMarkdown(content));
        } else {
            message.append(element("p", content));
        }
    }

    for (const doc of readDocuments) {
        message.append(renderReadDocument(doc));
    }

    $("#welcome").hidden = true;
    messages.append(message);
    return message;
}

function appendTypingIndicator() {
    const message = element("article", "", "message message--assistant");
    const header = element("div", "", "message-header");
    const author = element("div", "", "message-author");
    author.append(element("span", "AI", "avatar-ai"), element("span", "Trợ lý"));
    header.append(author);
    message.append(header);

    const dots = element("div", "", "typing-dots");
    dots.append(element("span", "", "dot"), element("span", "", "dot"), element("span", "", "dot"), element("span", "Đang trả lời…"));
    message.append(dots);
    $("#welcome").hidden = true;
    messages.append(message);
    return message;
}

async function api(path, options) {
    let response;
    try {
        response = await fetch(`/api${path}`, { ...options, cache: "no-store" });
    } catch {
        throw new Error("Không kết nối được với máy chủ.");
    }
    if (response.status === 204) {
        return;
    }
    const data = await response.json().catch(() => null);
    if (!response.ok || data === null) {
        const detail = typeof data?.detail === "string" ? data.detail : data?.detail?.[0]?.msg;
        throw new Error(detail || "Không xử lý được yêu cầu. Hãy thử lại.");
    }
    return data;
}

function jsonOptions(method, data) {
    return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) };
}

function syncControls() {
    newButton.disabled = busy;
    memoryButton.disabled = busy;
    for (const selector of ["#rename-conversation", "#delete-conversation", "#attach-file", "#question", "#send-button"]) {
        $(selector).disabled = busy || !active;
    }
    for (const button of document.querySelectorAll(".mode-option")) {
        button.disabled = busy || !active;
    }
    for (const button of document.querySelectorAll(".prompt-chip")) {
        button.disabled = busy || !active;
    }
    for (const button of document.querySelectorAll("#conversation-list button, #pending-files button, #memory-view button")) {
        button.disabled = busy || (button.id === "clear-memory" && !$("#memory-list button"));
    }
}

async function refreshMemoryBadge() {
    try {
        const items = await api("/memory");
        memoryCountBadge.textContent = String(items.length);
        memoryCountBadge.hidden = items.length === 0;
    } catch {
        memoryCountBadge.hidden = true;
    }
}

async function runAction(action, status = "") {
    if (busy) {
        return;
    }
    busy = true;
    chatError.textContent = "";
    memoryFeedback.textContent = "";
    waiting.textContent = status;
    syncControls();
    try {
        await action();
    } catch (error) {
        (memoryView.hidden ? chatError : memoryFeedback).textContent = error.message;
    } finally {
        busy = false;
        waiting.textContent = "";
        syncControls();
    }
}

function toggleSidebar(open) {
    document.body.toggleAttribute("data-sidebar-open", open);
    $("#sidebar-backdrop").hidden = !open;
    $("#menu-toggle").setAttribute("aria-expanded", String(open));
    $("#menu-toggle").setAttribute("aria-label", open ? "Đóng thanh bên" : "Mở thanh bên");
}

async function removeConversation(item) {
    if (!window.confirm(`Xóa cuộc trò chuyện “${item.title}”?`)) {
        return;
    }
    await runAction(async () => {
        await api(`/conversations/${item.id}`, { method: "DELETE" });
        const wasActive = active?.id === item.id;
        conversations = conversations.filter((conv) => conv.id !== item.id);
        if (!conversations.length) {
            await createConversation();
            return;
        }
        if (wasActive || !active) {
            await openConversation(conversations[0].id);
        } else {
            renderConversations();
        }
    });
}

function renderConversations() {
    historyList.replaceChildren();
    for (const item of conversations) {
        const isActive = !chatView.hidden && active?.id === item.id;
        const row = element("li", "", "conversation-row");
        if (isActive) {
            row.dataset.active = "true";
        }

        const button = element("button", item.title, "conversation-item");
        button.type = "button";
        button.title = item.title;
        if (isActive) {
            button.setAttribute("aria-current", "true");
        }
        button.addEventListener("click", () => runAction(() => openConversation(item.id)));

        const del = element("button", "×", "conversation-delete");
        del.type = "button";
        del.title = `Xóa “${item.title}”`;
        del.setAttribute("aria-label", `Xóa cuộc trò chuyện ${item.title}`);
        del.addEventListener("click", (event) => {
            event.stopPropagation();
            removeConversation(item);
        });

        row.append(button, del);
        historyList.append(row);
    }
}

function renderAttachments() {
    $("#pending-files").replaceChildren(
        ...attachments.map((file, index) =>
            fileCard(file, () => {
                attachments.splice(index, 1);
                renderAttachments();
            }),
        ),
    );
}

function addAttachments(files) {
    for (const file of files) {
        if (attachments.length >= 4) {
            chatError.textContent = "Mỗi tin nhắn đính kèm tối đa 4 tệp.";
            break;
        }
        if (!/\.(md|pdf|docx?)$/i.test(file.filename) || file.byte_size > 5 * 1024 * 1024) {
            chatError.textContent = "Chọn tệp .md, .pdf, .doc hoặc .docx, tối đa 5 MB mỗi tệp.";
            continue;
        }
        if (
            !attachments.some(
                (current) =>
                    current.filename === file.filename &&
                    current.byte_size === file.byte_size &&
                    current.local.lastModified === file.local.lastModified,
            )
        ) {
            attachments.push(file);
        }
    }
    renderAttachments();
}

async function openConversation(id) {
    const same = active?.id === id;
    active = id ? await api(`/conversations/${id}`) : null;
    const url = new URL(location.href);
    if (active) {
        url.searchParams.set("conversation", active.id);
    } else {
        url.searchParams.delete("conversation");
    }
    history.replaceState(null, "", url);
    chatView.hidden = false;
    memoryView.hidden = true;
    memoryButton.removeAttribute("aria-current");
    $("#conversation-actions").hidden = false;
    $("#conversation-title").textContent = active?.title ?? "Chatbox";
    if (!same) {
        questionInput.value = "";
        autoResizeInput();
        attachments = [];
        renderAttachments();
    }
    messages.replaceChildren();
    $("#welcome").hidden = false;
    for (const message of active?.messages ?? []) {
        appendMessage(message.role, message.content, message.attachments, message.read_documents);
    }
    conversation.scrollTop = conversation.scrollHeight;
    renderConversations();
    toggleSidebar(false);
}

async function createConversation() {
    const item = await api("/conversations", jsonOptions("POST", {}));
    conversations.unshift(item);
    await openConversation(item.id);
    questionInput.focus();
}

async function maybeAutoTitle(question, files) {
    if (!active || active.title !== "Cuộc trò chuyện mới") {
        return;
    }
    const raw = question || (files[0] ? `Tài liệu: ${files[0].filename}` : "");
    const title = raw.replace(/\s+/g, " ").trim().slice(0, 60);
    if (!title) {
        return;
    }
    try {
        const updated = await api(`/conversations/${active.id}`, jsonOptions("PATCH", { title }));
        active.title = updated.title;
        conversations = conversations.map((item) => (item.id === updated.id ? updated : item));
        $("#conversation-title").textContent = updated.title;
        renderConversations();
    } catch {
        // Bỏ qua nếu đổi tên tự động thất bại.
    }
}

form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = questionInput.value.trim();
    if (!active || (!question && !attachments.length)) {
        chatError.textContent = "Nhập câu hỏi hoặc đính kèm tệp.";
        return;
    }
    runAction(async () => {
        const formData = new FormData();
        formData.set("question", question);
        formData.set("mode", answerMode);
        const sentFiles = [...attachments];
        for (const file of sentFiles) {
            formData.append("files", file.local);
        }

        const pending = appendMessage(
            "user",
            question || "Đọc tài liệu đính kèm.",
            sentFiles.map((file) => ({ filename: file.filename, byte_size: file.byte_size })),
        );
        const typing = appendTypingIndicator();
        conversation.scrollTop = conversation.scrollHeight;

        try {
            const reply = await api(`/conversations/${active.id}/turns`, { method: "POST", body: formData });
            typing.remove();
            pending.remove();
            appendMessage("user", question || "Đọc tài liệu đính kèm.", reply.attachments);
            const routeLabel = answerMode === "auto" ? reply.route : null;
            appendMessage("assistant", reply.answer, [], reply.read_documents, routeLabel);
            questionInput.value = "";
            autoResizeInput();
            attachments = [];
            renderAttachments();
            conversation.scrollTop = conversation.scrollHeight;
            await maybeAutoTitle(question, sentFiles);
            await refreshMemoryBadge();
        } catch (error) {
            typing.remove();
            pending.remove();
            $("#welcome").hidden = messages.childElementCount > 0;
            throw error;
        }
    }).then(() => questionInput.focus());
});

questionInput.addEventListener("input", autoResizeInput);
questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!busy && active) {
            form.requestSubmit();
        }
    }
});

for (const button of document.querySelectorAll(".mode-option")) {
    button.addEventListener("click", () => setMode(button.dataset.mode));
}

for (const chip of document.querySelectorAll(".prompt-chip")) {
    chip.addEventListener("click", () => {
        questionInput.value = chip.dataset.prompt || "";
        autoResizeInput();
        questionInput.focus();
    });
}

function setupDropZone(zone, onFiles) {
    let depth = 0;
    zone.addEventListener("dragenter", (event) => {
        if (!event.dataTransfer?.types?.includes("Files")) {
            return;
        }
        event.preventDefault();
        depth += 1;
        zone.classList.add("is-dragover");
    });
    zone.addEventListener("dragover", (event) => {
        if (!event.dataTransfer?.types?.includes("Files")) {
            return;
        }
        event.preventDefault();
    });
    zone.addEventListener("dragleave", () => {
        depth = Math.max(0, depth - 1);
        if (depth === 0) {
            zone.classList.remove("is-dragover");
        }
    });
    zone.addEventListener("drop", (event) => {
        event.preventDefault();
        depth = 0;
        zone.classList.remove("is-dragover");
        if (event.dataTransfer?.files?.length) {
            onFiles(Array.from(event.dataTransfer.files));
        }
    });
}

setupDropZone(chatView, (files) => {
    chatError.textContent = "";
    addAttachments(files.map((local) => ({ local, filename: local.name, byte_size: local.size })));
});

setupDropZone(memoryView, (files) => {
    uploadMemoryFiles(files);
});

$("#attach-file").addEventListener("click", () => documentInput.click());
documentInput.addEventListener("change", () => {
    chatError.textContent = "";
    addAttachments(Array.from(documentInput.files, (local) => ({ local, filename: local.name, byte_size: local.size })));
    documentInput.value = "";
});

$("#menu-toggle").addEventListener("click", () => toggleSidebar(!document.body.hasAttribute("data-sidebar-open")));
$("#sidebar-backdrop").addEventListener("click", () => toggleSidebar(false));
newButton.addEventListener("click", () => runAction(createConversation));

$("#rename-conversation").addEventListener("click", () => {
    const title = window.prompt("Tên cuộc trò chuyện", active.title)?.trim();
    if (!title || title === active.title) {
        return;
    }
    runAction(async () => {
        const updated = await api(`/conversations/${active.id}`, jsonOptions("PATCH", { title }));
        active.title = updated.title;
        conversations = conversations.map((item) => (item.id === updated.id ? updated : item));
        $("#conversation-title").textContent = updated.title;
        renderConversations();
    });
});

$("#delete-conversation").addEventListener("click", () => {
    if (active) {
        removeConversation(active);
    }
});

function memoryMetadata(item) {
    const kind = item.kind === "document" ? "Tài liệu" : "Ghi chú";
    const date = new Date(item.created_at.replace(" ", "T") + "Z");
    return `${kind} · ${date.toLocaleString("vi-VN")}`;
}

function statusPill(status) {
    const isReview = status === "needs_review";
    return element("span", isReview ? "Cần kiểm tra" : "Đã lưu", `status-pill ${isReview ? "is-review" : "is-learned"}`);
}

async function showMemoryItem(id) {
    const item = await api(`/memory/${id}`);
    const detail = $("#memory-detail");

    const header = element("div", "", "memory-detail-header");
    const titleWrap = element("div");
    titleWrap.append(element("h3", item.source));
    const meta = element("div", "", "memory-meta");
    meta.append(statusPill(item.status), element("span", memoryMetadata(item)));
    titleWrap.append(meta);

    const actions = element("div", "", "memory-detail-actions");
    if (item.can_reprocess) {
        const retry = element("button", "Xử lý lại", "quiet");
        retry.type = "button";
        retry.addEventListener("click", () =>
            runAction(async () => {
                memoryFeedback.textContent = "Đang xử lý lại tài liệu…";
                const result = await api(`/memory/${id}/reprocess`, { method: "POST" });
                await renderMemory();
                await showMemoryItem(id);
                memoryFeedback.textContent =
                    result.status === "learned"
                        ? "Đã xử lý lại tài liệu."
                        : "Giữ bản cũ. Tài liệu cần kiểm tra.";
            }),
        );
        actions.append(retry);
    }

    const remove = element("button", "Xóa", "quiet danger");
    remove.type = "button";
    remove.addEventListener("click", () => {
        if (window.confirm(`Xóa tài liệu “${item.source}”?`)) {
            runAction(async () => {
                await api(`/memory/${id}`, { method: "DELETE" });
                await renderMemory();
            });
        }
    });
    actions.append(remove);

    header.append(titleWrap, actions);
    detail.replaceChildren(header);

    if (item.review_reason) {
        detail.append(element("p", item.review_reason, "feedback error"));
    }

    if (item.extracted_text !== null && item.extracted_text !== undefined) {
        const fullPanel = element("pre", item.extracted_text, "document-text");
        fullPanel.tabIndex = 0;
        detail.append(fullPanel);
    } else if (item.chunks?.length) {
        const text = element("pre", item.chunks.map((c) => c.text).join("\n\n"), "document-text");
        text.tabIndex = 0;
        detail.append(text);
    }

    for (const button of $("#memory-list").querySelectorAll("button")) {
        button.setAttribute("aria-current", String(button.dataset.id === String(id)));
    }
}

async function renderMemory() {
    const list = $("#memory-list");
    const query = $("#memory-search").value.trim();
    const items = await api(`/memory?q=${encodeURIComponent(query)}`);
    list.replaceChildren();
    $("#memory-detail").replaceChildren();
    $("#clear-memory").hidden = query.length > 0;
    if (!query) {
        memoryCountBadge.textContent = String(items.length);
        memoryCountBadge.hidden = items.length === 0;
    }
    if (!items.length) {
        list.append(element("p", query ? "Không tìm thấy tài liệu phù hợp." : "Chưa có tài liệu nào được lưu.", "feedback"));
        return;
    }
    for (const item of items) {
        const button = element("button", "", "memory-item");
        button.type = "button";
        button.dataset.id = item.id;
        const meta = element("div", "", "memory-meta");
        meta.append(statusPill(item.status), element("span", memoryMetadata(item)));
        button.append(element("span", item.source), meta);
        button.addEventListener("click", () => runAction(() => showMemoryItem(item.id)));
        list.append(button);
    }
    await showMemoryItem(items[0].id);
}

function uploadMemoryFiles(files) {
    const valid = files.filter((f) => /\.(md|pdf|docx?)$/i.test(f.name) && f.size <= 5 * 1024 * 1024);
    if (!valid.length) {
        memoryFeedback.textContent = "Chọn tệp .md, .pdf, .doc hoặc .docx, tối đa 5 MB mỗi tệp.";
        return;
    }
    if (valid.length > 4) {
        memoryFeedback.textContent = "Mỗi lần tải tối đa 4 tệp.";
        return;
    }
    runAction(async () => {
        const formData = new FormData();
        for (const file of valid) {
            formData.append("files", file);
        }
        const res = await api("/memory/upload", { method: "POST", body: formData });
        await renderMemory();
        const warnCount = res.items.filter((i) => i.review_reason).length;
        memoryFeedback.textContent = warnCount
            ? `Đã tải lên ${res.items.length} tệp (${warnCount} tệp cần kiểm tra).`
            : `Đã lưu ${res.items.length} tệp.`;
    }, "Đang xử lý tài liệu…");
}

$("#memory-upload").addEventListener("click", () => memoryFileInput.click());
memoryFileInput.addEventListener("change", () => {
    const files = Array.from(memoryFileInput.files || []);
    memoryFileInput.value = "";
    if (files.length) {
        uploadMemoryFiles(files);
    }
});

memoryButton.addEventListener("click", () =>
    runAction(async () => {
        if (!memoryView.hidden) {
            await openConversation(active?.id);
            return;
        }
        memoryView.hidden = false;
        chatView.hidden = true;
        $("#conversation-actions").hidden = true;
        $("#conversation-title").textContent = "Tài liệu đã lưu";
        memoryButton.setAttribute("aria-current", "page");
        renderConversations();
        toggleSidebar(false);
        await renderMemory();
    }),
);

$("#memory-search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    runAction(renderMemory);
});

$("#clear-memory").addEventListener("click", () => {
    if (window.confirm("Xóa toàn bộ tài liệu đã lưu?")) {
        runAction(async () => {
            await api("/memory", { method: "DELETE" });
            await renderMemory();
        });
    }
});

setMode("auto");

runAction(async () => {
    conversations = await api("/conversations");
    await refreshMemoryBadge();
    const requestedId = new URLSearchParams(location.search).get("conversation");
    const selected = conversations.find((item) => String(item.id) === requestedId) ?? conversations[0];
    if (selected) {
        await openConversation(selected.id);
    } else {
        await createConversation();
    }
});
