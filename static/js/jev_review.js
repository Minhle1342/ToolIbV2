(() => {
    const byId = (id) => document.getElementById(id);
    const dialog = byId('jevReviewDialog');
    const list = byId('jevReviewList');
    const detail = byId('jevReviewDetail');
    const runButton = byId('jevReviewRun');
    const runMode = byId('jevReviewRunMode');
    const toothpasteSize = byId('jevReviewToothpasteSize');
    const toothbrushSize = byId('jevReviewToothbrushSize');
    const eligible = new Set(['Colgate_Other', 'TB_Other']);
    const statusText = {
        queued: 'Chờ chạy', working: 'Đang gọi Jev', ready: 'Có kết quả',
        kept: 'Giữ nhãn cũ', applied: 'Đã lưu SKU', unsaved: 'Chưa lưu SKU',
        error: 'Lỗi', stale: 'Box đã thay đổi'
    };
    let session;

    const element = (tag, text, className) => {
        const node = document.createElement(tag);
        if (text) node.textContent = text;
        if (className) node.className = className;
        return node;
    };

    const button = (text, action, primary = false) => {
        const node = element('button', text, 'jev-review-button border-border' + (primary ? ' jev-review-primary' : ''));
        node.type = 'button';
        node.onclick = action;
        return node;
    };

    function boxPosition(rect) {
        // Fabric's center includes the stroke width, which can change when another box is relabeled.
        const anchor = new fabric.Point(rect.left, rect.top);
        const origin = rect.group ? fabric.util.transformPoint(anchor, rect.group.calcTransformMatrix()) : anchor;
        const { w, h } = editor.getRectYoloBox(rect);
        return { x: origin.x / editor.imageWidth, y: origin.y / editor.imageHeight, w, h };
    }

    function isCurrent(review, row, classId = row.box.class_id) {
        if (session !== review || currentImage?.id !== review.imageId ||
            !editor.canvas.getObjects('rect').includes(row.rect) ||
            row.rect.classId !== classId ||
            projectClasses[classId] !== (row.appliedName || row.source)) {
            return false;
        }
        const coordinates = boxPosition(row.rect);
        const expected = row.position;
        return ['x', 'y', 'w', 'h'].every(key => Math.abs(coordinates[key] - expected[key]) < 0.000001);
    }

    async function post(review, action, payload) {
        const response = await fetch('/api/jev-review/images/' + review.imageId + '/' + action, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            signal: review.controller.signal
        });
        const data = await response.json();
        if (!response.ok) {
            const error = new Error(data.error || 'Backend không xử lý được yêu cầu.');
            error.status = response.status;
            throw error;
        }
        return data;
    }

    function takeSnapshot() {
        const rows = editor.canvas.getObjects('rect')
            .filter(rect => eligible.has(projectClasses[rect.classId]))
            .map(rect => ({
                rect,
                source: projectClasses[rect.classId],
                box: { class_id: rect.classId, ...editor.getRectYoloBox(rect) },
                position: boxPosition(rect),
                status: 'queued'
            }));
        return {
            imageId: currentImage.id, filename: currentImage.filename, rows, selected: 0,
            controller: new AbortController(), running: false, applying: false,
            mode: 'suggestions', history: [], historySelected: 0
        };
    }

    async function getSuggestion(review, group) {
        const rows = [];
        for (const row of group) {
            if (isCurrent(review, row)) {
                row.status = 'working';
                row.error = '';
                rows.push(row);
            } else {
                row.status = 'stale';
            }
        }
        const keepDetail = () => !group.includes(review.rows[review.selected]);
        render(keepDetail());
        if (!rows.length) return;
        try {
            const data = rows.length === 1 ? { items: [{ index: 0,
                result: await post(review, 'suggest', { box: rows[0].box }) }] }
                : await post(review, 'suggest-batch', { boxes: rows.map(row => row.box) });
            const results = new Map(data.items.map(item => [item.index, item]));
            for (const [index, row] of rows.entries()) {
                if (!isCurrent(review, row)) {
                    row.status = 'stale';
                    continue;
                }
                const item = results.get(index);
                if (!item?.result) {
                    row.status = 'error';
                    row.error = item?.error || 'Không nhận được kết quả cho box này.';
                    row.timedOut = false;
                    continue;
                }
                row.result = item.result;
                row.choice = item.result.candidates.some(sku => sku.barcode === item.result.choice) ? item.result.choice : '';
                row.view = 0;
                row.status = 'ready';
            }
        } catch (error) {
            for (const row of rows) {
                row.status = isCurrent(review, row) ? 'error' : 'stale';
                row.error = error.status === 413 ? 'Nhóm quá lớn. Thử lại box này riêng lẻ.' : error.message;
                row.timedOut = error.status === 504;
            }
        } finally {
            render(keepDetail());
        }
    }

    function requestSizes() {
        if (runMode.value === 'single') return { Colgate_Other: 1, TB_Other: 1 };
        if (runMode.value === 'recommended') return { Colgate_Other: 1, TB_Other: 6 };
        if (!toothpasteSize.checkValidity() || !toothbrushSize.checkValidity()) return null;
        return { Colgate_Other: toothpasteSize.valueAsNumber, TB_Other: toothbrushSize.valueAsNumber };
    }

    async function run(review, rows, sizes = {}) {
        if (review.running || !rows.length) return;
        review.running = true;
        const queue = [];
        for (const source of eligible) {
            const matching = rows.filter(row => row.source === source);
            const size = sizes[source] || 1;
            for (let offset = 0; offset < matching.length; offset += size) {
                queue.push(matching.slice(offset, offset + size));
            }
        }
        const worker = async () => {
            while (queue.length && session === review && currentImage?.id === review.imageId) {
                await getSuggestion(review, queue.shift());
            }
        };
        render();
        await Promise.all(Array.from({ length: Math.min(3, queue.length) }, worker));
        review.running = false;
        render(review.rows[review.selected]?.status === 'ready');
    }

    function finish(review, row, action) {
        row.status = action;
        const candidate = review.rows.findIndex((item, index) => index > review.selected && item.status === 'ready');
        const firstReady = review.rows.findIndex(item => item.status === 'ready');
        if (candidate >= 0 || firstReady >= 0) review.selected = Math.max(candidate, firstReady);
        render();
    }

    function matchingSuggestions(review, row) {
        if (!row.choice || row.choice !== row.result?.choice) return [];
        return review.rows.filter(item =>
            item.status === 'ready' && item.source === row.source && item.choice === row.choice &&
            item.result.choice === row.choice && item.result.reference_version === row.result.reference_version &&
            isCurrent(review, item)
        );
    }

    async function applyChoice(review, row, group = [row]) {
        if (review.applying || !row.choice) return;
        if (row.status === 'unsaved') {
            await saveSku(review, row);
            return;
        }
        if (!isCurrent(review, row)) {
            finish(review, row, 'stale');
            return;
        }
        review.applying = true;
        row.error = '';
        render();
        try {
            const result = await post(review, 'classes', {
                source: row.source, barcode: row.choice, reference_version: row.result.reference_version,
                history_ids: group.map(item => item.result.history_id).filter(Number.isInteger)
            });
            if (!isCurrent(review, row)) {
                finish(review, row, 'stale');
                return;
            }
            projectClasses = result.classes;
            currentWorkspace.renderClasses();
            currentWorkspace.renderClassFilters();
            const oldDrawingClass = editor.currentClassId;
            for (const item of group) {
                if (!isCurrent(review, item)) {
                    item.status = 'stale';
                    continue;
                }
                editor.canvas.discardActiveObject();
                editor.canvas.setActiveObject(item.rect);
                editor.setActiveClass(result.class_id);
                item.appliedName = result.class_name;
                item.appliedClassId = result.class_id;
                item.position = boxPosition(item.rect);
                item.status = 'unsaved';
            }
            editor.currentClassId = oldDrawingClass;
            window.collabSocket?.emit('notify_classes_changed', { project_id: Number(PROJECT_ID) });
        } catch (error) {
            row.error = error.message;
        } finally {
            review.applying = false;
            if (row.appliedName) await saveSku(review, row);
            else render();
        }
    }

    async function saveSku(review, row) {
        if (!isCurrent(review, row, row.appliedClassId)) {
            finish(review, row, 'stale');
            return;
        }
        review.applying = true;
        const pending = review.rows.filter(item =>
            item.status === 'unsaved' && isCurrent(review, item, item.appliedClassId)
        );
        for (const item of pending) item.error = '';
        render();
        try {
            await currentWorkspace.save(true, { preserveDraft: true });
            for (const item of pending) item.status = 'applied';
            const classList = byId('classList');
            const classRow = classList?.querySelector('[data-class-id="' + row.appliedClassId + '"]');
            if (classRow?.offsetParent) {
                const listBounds = classList.getBoundingClientRect();
                const rowBounds = classRow.getBoundingClientRect();
                if (rowBounds.bottom > listBounds.bottom) classList.scrollTop += rowBounds.bottom - listBounds.bottom;
                else if (rowBounds.top < listBounds.top) classList.scrollTop += rowBounds.top - listBounds.top;
            }
            finish(review, row, 'applied');
        } catch (error) {
            for (const item of pending) {
                item.conflict = error.status === 409;
                item.error = item.conflict
                    ? 'Nhãn trên server đã đổi. Bản nháp vẫn ở canvas. Hãy đối chiếu trước khi tải lại.'
                    : 'Chưa lưu được SKU. ' + error.message;
            }
        } finally {
            review.applying = false;
            render();
        }
    }

    function figure(label, url) {
        const node = element('figure');
        const image = element('img');
        image.alt = label;
        image.src = url;
        node.append(element('figcaption', label), image);
        return node;
    }

    async function openHistory(review) {
        review.mode = 'history';
        review.historyLoading = true;
        review.historyError = '';
        render();
        try {
            const response = await fetch(historyUrl(review), { signal: review.controller.signal });
            if (!response.ok) throw new Error('Không đọc được lịch sử Jev.');
            const result = await response.json();
            const selectedId = review.history[review.historySelected]?.id;
            review.history = result.items;
            review.historySelected = Math.max(0, review.history.findIndex(record => record.id === selectedId));
        } catch (error) {
            review.historyError = error.message;
        } finally {
            review.historyLoading = false;
            render();
        }
    }

    function historyUrl(review) {
        return '/api/jev-review/images/' + review.imageId + '/history';
    }

    function historySku(record) {
        const code = record.selected_barcode || record.result.choice;
        return record.result.candidates.find(sku => sku.barcode === code);
    }

    function samePosition(a, b, tolerance = 0.5) {
        return ['x', 'y', 'w', 'h'].every(key => {
            const size = ['x', 'w'].includes(key) ? editor.imageWidth : editor.imageHeight;
            return Math.abs(a[key] - b[key]) * size <= tolerance;
        });
    }

    function historyTarget(record) {
        if (!record.image_matches) return {};
        const matches = editor.canvas.getObjects('rect').filter(rect =>
            samePosition(boxPosition(rect), record.position, 3)
        );
        return matches.length === 1 ? { rect: matches[0], manual: false }
            : { rect: currentWorkspace.getActiveRectObjects().length === 1
                ? currentWorkspace.getActiveRectObjects()[0] : null, manual: true };
    }

    async function reapplyHistory(review, record, target) {
        if (review.applying || currentImage?.id !== review.imageId) return;
        const before = boxPosition(target);
        const originalClass = target.classId;
        review.applying = true;
        review.historyMessage = '';
        render();
        try {
            const result = await post(review, 'history/' + record.id + '/class', {});
            if (currentImage?.id !== review.imageId || !editor.canvas.getObjects('rect').includes(target)
                || target.classId !== originalClass || !samePosition(boxPosition(target), before)) {
                throw new Error('Box đã thay đổi. Kiểm tra lại box trước khi áp.');
            }
            projectClasses = result.classes;
            currentWorkspace.renderClasses();
            currentWorkspace.renderClassFilters();
            const drawingClass = editor.currentClassId;
            editor.canvas.discardActiveObject();
            editor.canvas.setActiveObject(target);
            editor.setActiveClass(result.class_id);
            editor.currentClassId = drawingClass;
            await currentWorkspace.save(true, { preserveDraft: true });
            window.collabSocket?.emit('notify_classes_changed', { project_id: Number(PROJECT_ID) });
            review.historyMessage = 'Đã lưu SKU vào file nhãn.';
        } catch (error) {
            review.historyMessage = error.status === 409
                ? 'Chưa lưu được. Phiên bản ảnh hoặc nhãn đã thay đổi.'
                : 'Chưa lưu được. ' + error.message;
        } finally {
            review.applying = false;
            render();
        }
    }

    function renderHistory(review) {
        byId('jevReviewProgress').textContent = review.historyLoading ? 'Đang tải lịch sử…'
            : review.history.length + ' kết quả đã lưu';
        list.replaceChildren();
        detail.replaceChildren();
        if (review.historyError) {
            detail.append(element('p', review.historyError), button('Tải lại lịch sử', () => openHistory(review)));
            return;
        }
        if (review.historyLoading) return;
        review.history.forEach((record, index) => {
            const item = button(historySku(record)?.name || record.source_class, () => {
                review.historySelected = index;
                review.historyMessage = '';
                render();
            });
            item.className = 'jev-review-row';
            item.disabled = review.applying;
            item.setAttribute('aria-pressed', String(review.historySelected === index));
            item.append(element('span', new Date(record.created_at).toLocaleString('vi-VN'), 'text-content-muted'));
            list.append(item);
        });
        const record = review.history[review.historySelected];
        if (!record) {
            detail.append(element('p', 'Ảnh này chưa có kết quả Jev được lưu.'));
            return;
        }
        const sku = historySku(record);
        const suggested = record.result.candidates.find(candidate => candidate.barcode === record.result.choice);
        const suggestion = suggested?.name || (record.result.choice === 'outside_catalog' ? 'Ngoài danh mục' : 'Thiếu chi tiết');
        const probability = record.result.probabilities[record.result.choice];
        detail.append(element('h3', sku ? sku.barcode + ' · ' + sku.name : suggestion));
        detail.append(element('p', 'Jev gợi ý ' + suggestion +
            (typeof probability === 'number' ? ' (' + Math.round(probability * 100) + '%)' : '')));
        if (record.selected_name) detail.append(element('p', 'SKU đã chọn ' + record.selected_name));
        const { rect, manual } = historyTarget(record);
        const pictures = element('div', '', 'jev-review-pictures');
        pictures.append(figure('Crop đã lưu', historyUrl(review) + '/' + record.id + '/crop'));
        if (rect) {
            const bounds = boxPosition(rect);
            const preview = document.createElement('canvas');
            const width = editor.imageWidth;
            const height = editor.imageHeight;
            preview.width = Math.max(1, Math.round(bounds.w * width));
            preview.height = Math.max(1, Math.round(bounds.h * height));
            const image = editor.backgroundImage?.getElement();
            const ctx = preview.getContext('2d');
            if (image && ctx) {
                ctx.drawImage(image, bounds.x * width, bounds.y * height, bounds.w * width, bounds.h * height,
                    0, 0, preview.width, preview.height);
                pictures.append(figure('Box hiện tại', preview.toDataURL('image/jpeg', .85)));
            }
        }
        detail.append(pictures);
        const message = !record.image_matches ? 'Ảnh gốc đã thay đổi hoặc không còn đọc được.'
            : !sku ? 'Kết quả này không có SKU để áp lại.'
            : !rect ? 'Không xác định được box theo vị trí. Đóng bảng, chọn một box trên canvas rồi mở lại Lịch sử.'
            : 'Box hiện tại: ' + projectClasses[rect.classId];
        detail.append(element('p', message));
        if (review.historyMessage) detail.append(element('p', review.historyMessage));
        const apply = button(manual ? 'Áp lại vào box đang chọn' : 'Áp lại', () => reapplyHistory(review, record, rect), true);
        apply.disabled = review.applying || !sku || !rect || !record.image_matches;
        detail.append(apply);
    }

    function renderReady(review, row) {
        const { result } = row;
        const suggestion = result.candidates.find(sku => sku.barcode === result.choice);
        const selected = result.candidates.find(sku => sku.barcode === row.choice);
        const probability = result.probabilities[result.choice];
        const message = suggestion ? suggestion.name + ' · ' + suggestion.barcode
            : result.choice === 'outside_catalog' ? 'Ngoài danh mục' : 'Thiếu chi tiết';
        detail.append(element('p', 'Jev: ' + message + (typeof probability === 'number' ? ' (' + Math.round(probability * 100) + '%)' : '')));
        const pictures = element('div', '', 'jev-review-pictures');
        pictures.append(figure('Crop của box', result.crop));
        if (selected) {
            const reference = figure('Ảnh tham chiếu ' + (row.view + 1) + '/' + selected.views,
                '/api/jev-review/references/' + selected.barcode + '/' + row.view);
            if (selected.views > 1) {
                reference.append(button('Góc tiếp theo', () => {
                    row.view = (row.view + 1) % selected.views;
                    render();
                }));
            }
            pictures.append(reference);
        }
        detail.append(pictures);
        const label = element('label', 'SKU sẽ áp dụng');
        const select = element('select', '', 'jev-review-select bg-surface text-content border-border');
        select.append(new Option('Chọn SKU', ''));
        for (const sku of result.candidates) select.append(new Option(sku.barcode + ' · ' + sku.name, sku.barcode));
        select.value = row.choice;
        select.disabled = review.applying;
        select.onchange = () => {
            row.choice = select.value;
            row.view = 0;
            render();
            detail.querySelector('select')?.focus();
        };
        label.append(select);
        detail.append(label);
        const actions = element('div', '', 'jev-review-actions');
        const accept = button('Áp SKU', () => applyChoice(review, row), true);
        accept.disabled = !selected || review.applying;
        const keep = button('Giữ nhãn cũ', () => finish(review, row, 'kept'));
        keep.disabled = review.applying;
        actions.append(accept, keep);
        const bulk = button('', () => applyChoice(review, row, matchingSuggestions(review, row)));
        bulk.id = 'jevReviewApplyMatches';
        actions.append(bulk);
        detail.append(actions);
        updateGroupButton(review, row);
    }

    function updateGroupButton(review, row) {
        const bulk = byId('jevReviewApplyMatches');
        if (!bulk || !row || row.status !== 'ready') return;
        const matches = matchingSuggestions(review, row);
        bulk.hidden = matches.length < 2;
        bulk.disabled = review.applying || matches.length < 2;
        bulk.textContent = 'Áp cùng SKU cho ' + matches.length + ' box';
    }

    function rowStatus(row) {
        if (row.status === 'error' && row.timedOut) return 'OpenRouter quá thời gian chờ';
        if (row.status !== 'ready') return statusText[row.status];
        if (row.result.choice === 'outside_catalog') return 'Ngoài danh mục';
        if (row.result.choice === 'insufficient_detail') return 'Thiếu chi tiết';
        return row.result.candidates.find(sku => sku.barcode === row.result.choice)?.name || statusText.ready;
    }

    function render(keepDetail = false) {
        if (!dialog.open || !session) return;
        const review = session;
        byId('jevReviewImage').textContent = review.filename;
        const inHistory = review.mode === 'history';
        const custom = runMode.value === 'custom';
        const sizes = requestSizes();
        byId('jevReviewModePanel').hidden = inHistory;
        byId('jevReviewCustomSizes').hidden = !custom;
        runMode.disabled = review.running || review.applying;
        toothpasteSize.disabled = runMode.disabled;
        toothbrushSize.disabled = runMode.disabled;
        byId('jevReviewModeSummary').textContent = !sizes ? 'Nhập số nguyên từ 1 đến 12 cho từng nhóm.'
            : custom ? 'Số box tối đa mỗi request'
            : 'Kem đánh răng: ' + sizes.Colgate_Other + ' · Bàn chải: ' + sizes.TB_Other + ' mỗi request';
        byId('jevReviewSuggestions').setAttribute('aria-pressed', String(!inHistory));
        byId('jevReviewHistory').setAttribute('aria-pressed', String(inHistory));
        byId('jevReviewSuggestions').disabled = review.applying;
        byId('jevReviewHistory').disabled = review.applying || review.historyLoading;
        runButton.hidden = inHistory;
        byId('jevReviewClose').disabled = review.applying;
        if (inHistory) {
            renderHistory(review);
            return;
        }
        const resolved = review.rows.filter(row => ['ready', 'applied', 'kept', 'unsaved'].includes(row.status)).length;
        const done = review.rows.filter(row => ['applied', 'kept'].includes(row.status)).length;
        const failed = review.rows.filter(row => ['error', 'stale'].includes(row.status)).length;
        const saveHint = review.applying ? ' · Đang lưu SKU…'
            : review.rows.some(row => row.status === 'unsaved') ? ' · Có SKU chưa lưu' : '';
        byId('jevReviewProgress').textContent = resolved + '/' + review.rows.length + ' có kết quả · ' + done + ' đã duyệt'
            + (failed ? ' · ' + failed + ' cần thử lại' : '') + saveHint;
        runButton.disabled = review.running || review.applying || !sizes || !review.rows.some(row => row.status === 'queued');
        list.replaceChildren();
        review.rows.forEach((row, index) => {
            const item = button('#' + (index + 1) + ' · ' + row.source, () => {
                review.selected = index;
                render();
            });
            item.className = 'jev-review-row';
            item.disabled = review.applying;
            item.setAttribute('aria-pressed', String(review.selected === index));
            item.append(element('span', rowStatus(row), 'text-content-muted'));
            list.append(item);
        });
        if (keepDetail) {
            updateGroupButton(review, review.rows[review.selected]);
            return;
        }
        detail.replaceChildren();
        const row = review.rows[review.selected];
        if (!row) {
            detail.append(element('p', 'Ảnh này không có box Colgate_Other hoặc TB_Other.'));
            return;
        }
        detail.append(element('h3', 'Box #' + (review.selected + 1) + ' · ' + row.source));
        if (row.status === 'ready') renderReady(review, row);
        else if (row.status === 'applied') detail.append(element('p', row.appliedName + ' · Đã ghi vào file nhãn.'));
        else detail.append(element('p', rowStatus(row)));
        if (row.error) detail.append(element('p', row.error, 'text-red-500'));
        if (row.status === 'unsaved' && !row.conflict) {
            const retrySave = button('Thử lưu lại', () => applyChoice(review, row), true);
            retrySave.disabled = review.applying;
            detail.append(retrySave);
        }
        if (row.status === 'error') {
            const retry = button('Thử lại box này', () => run(review, [row]));
            retry.disabled = review.running;
            detail.append(retry);
        }
        if (row.status === 'stale') {
            detail.append(button('Cập nhật danh sách box', () => {
                review.controller.abort();
                session = takeSnapshot();
                render();
            }));
        }
    }

    byId('btnJevReview').onclick = () => {
        if (!currentImage || editor.loading || !editor.imageWidth) return;
        if (!session || session.imageId !== currentImage.id ||
            (!session.running && !session.applying && session.rows.some(row =>
                ['queued', 'working', 'ready', 'error'].includes(row.status) && !isCurrent(session, row)))) {
            session?.controller.abort();
            session = takeSnapshot();
        }
        dialog.showModal();
        render();
    };
    dialog.addEventListener('keydown', event => event.stopPropagation());
    dialog.addEventListener('cancel', event => {
        if (session?.applying) event.preventDefault();
    });
    byId('jevReviewClose').onclick = () => dialog.close();
    byId('jevReviewSuggestions').onclick = () => { session.mode = 'suggestions'; render(); };
    byId('jevReviewHistory').onclick = () => openHistory(session);
    runMode.onchange = () => render();
    toothpasteSize.oninput = toothbrushSize.oninput = () => render();
    runButton.onclick = () => {
        const sizes = requestSizes();
        if (sizes) run(session, session.rows.filter(row => row.status === 'queued'), sizes);
    };
})();
