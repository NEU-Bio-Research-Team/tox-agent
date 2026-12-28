import { useEffect, useMemo, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useParams, useSearchParams } from 'react-router';
import { Printer, X } from 'lucide-react';
import { getAnalysis, getSession, listAllMessages, listEventsThroughSnapshot } from '../../../shared/api/endpoints';
import type { Message } from '../../../shared/api/types';
import { Button } from '../../../shared/ui/button';
import { AnalysisPanel } from '../../analysis/AnalysisPanel';
import { AnswerBlock } from '../transcript/AnswerBlock';
import { buildPrintItems, printTitle } from './printModel';

/** A whole session as one document, for paper or for a PDF.
 *
 * It is a page of its own (no sidebar, no composer, light theme, nothing to click) that the browser's
 * own print engine turns into a PDF, so the text stays selectable and the layout is the one the screen
 * shows. It waits until every request it started has finished and every picture has loaded before it
 * offers to print, because a document printed half-loaded is the failure this page exists to avoid.
 *
 * `?autoprint=1` opens the print dialog by itself once the document is complete. */
export function SessionPrintPage() {
  const { sessionId = '' } = useParams();
  const [params] = useSearchParams();
  const autoprint = params.get('autoprint') === '1';

  const session = useQuery({ queryKey: ['print', 'session', sessionId], queryFn: () => getSession(sessionId) });
  const messages = useQuery({ queryKey: ['print', 'messages', sessionId], queryFn: () => listAllMessages(sessionId) });
  const events = useQuery({
    queryKey: ['print', 'events', sessionId],
    queryFn: () => listEventsThroughSnapshot(sessionId, session.data?.latest_event_sequence ?? 0),
    enabled: session.isSuccess,
  });

  const items = useMemo(
    () => buildPrintItems(messages.data?.messages ?? [], events.data ?? []),
    [messages.data, events.data],
  );
  const loaded = session.isSuccess && messages.isSuccess && (events.isSuccess || events.isError);
  const ready = useDocumentReady(loaded);
  useLightTheme();
  useDocumentTitle(session.data ? printTitle(session.data.title, today()) : null);

  const printed = useRef(false);
  useEffect(() => {
    if (autoprint && ready && !printed.current) {
      printed.current = true;
      window.print();
    }
  }, [autoprint, ready]);

  if (session.isError || messages.isError) {
    return <p className="p-8 text-sm text-danger">Không tải được session này để xuất.</p>;
  }

  return (
    <div className="print-doc min-h-screen bg-canvas text-ink" data-testid="print-doc" data-ready={ready ? 'true' : 'false'}>
      <div className="sticky top-0 z-10 flex flex-wrap items-center gap-3 border-b border-line bg-canvas/95 px-6 py-3 print:hidden">
        <Button size="sm" className="gap-1.5" disabled={!ready} onClick={() => window.print()}>
          <Printer className="size-4" /> Lưu thành PDF / In
        </Button>
        <Button size="sm" variant="outline" className="gap-1.5" onClick={() => window.close()}>
          <X className="size-4" /> Đóng
        </Button>
        <p className="min-w-0 flex-1 text-xs text-ink-tertiary">
          {ready
            ? 'Trong hộp thoại in, chọn "Lưu dưới dạng PDF" ở mục Máy in. Bật "Đồ họa nền" nếu muốn giữ màu nền của các khung.'
            : 'Đang tải toàn bộ session…'}
        </p>
      </div>

      <main className="mx-auto max-w-[780px] px-6 py-8 print:max-w-none print:p-0">
        <header className="mb-6 space-y-1 border-b border-line pb-4">
          <p className="text-xs font-semibold uppercase tracking-wide text-ink-tertiary">ToxAgent · bản xuất session</p>
          <h1 className="text-2xl font-semibold leading-tight text-ink">{session.data?.title || 'Session không có tên'}</h1>
          {session.data ? (
            <p className="text-xs text-ink-tertiary">
              {session.data.session_id} · tạo {formatTime(session.data.created_at)} · ngôn ngữ {session.data.preferred_language} ·{' '}
              {items.filter((i) => i.kind === 'message').length} tin nhắn · xuất {formatTime(new Date().toISOString())}
            </p>
          ) : null}
        </header>

        {!loaded ? <p className="text-sm text-ink-secondary">Đang tải toàn bộ session…</p> : null}
        {loaded && items.length === 0 ? <p className="text-sm text-ink-secondary">Session này chưa có nội dung.</p> : null}

        <div className="space-y-5">
          {items.map((item) =>
            item.kind === 'analysis' ? (
              <AnalysisBlock key={`analysis-${item.analysisId}`} sessionId={sessionId} analysisId={item.analysisId} />
            ) : (
              <PrintMessage key={item.message.message_id} message={item.message} sessionId={sessionId} />
            ),
          )}
        </div>

        <footer className="mt-8 border-t border-line pt-3 text-2xs leading-relaxed text-ink-tertiary">
          Kết quả là sàng lọc tính toán và bằng chứng đã được đối chiếu với nguồn của chúng; đây không phải đánh giá an toàn
          hay khuyến nghị lâm sàng. Mỗi con số trong câu trả lời truy được về kết quả hoặc tài liệu gốc trong ứng dụng.
        </footer>
      </main>
    </div>
  );
}

function AnalysisBlock({ sessionId, analysisId }: { sessionId: string; analysisId: string }) {
  const query = useQuery({ queryKey: ['print', 'analysis', sessionId, analysisId], queryFn: () => getAnalysis(sessionId, analysisId) });
  if (query.isError) {
    return <p className="text-xs text-ink-tertiary">Không tải được kết quả phân tích {analysisId}.</p>;
  }
  if (!query.data) return null;
  return (
    <section aria-label="Kết quả phân tích" className="space-y-2">
      <p className="text-xs font-semibold uppercase tracking-wide text-ink-tertiary">Kết quả phân tích</p>
      <div className="print-cards">
        <AnalysisPanel analysis={query.data} showExplain={false} />
      </div>
    </section>
  );
}

function PrintMessage({ message, sessionId }: { message: Message; sessionId: string }) {
  const text = message.parts.find((p) => p.type === 'text')?.content.text;
  const answer = message.parts.find((p) => p.type === 'answer_ref');
  const result = message.parts.find((p) => p.type === 'result_ref');
  const report = message.parts.find((p) => p.type === 'report_ref');
  const analysisRef = message.parts.find((p) => p.type === 'analysis_ref');
  const smiles = analysisRef?.content.smiles as string | undefined;
  const batch = analysisRef?.content.batch_smiles as string[] | undefined;
  const image = message.parts.some((p) => p.type === 'image_ref');

  if (message.role === 'user') {
    return (
      <section className="break-inside-avoid border-l-4 border-brand pl-3" aria-label="Tin nhắn của bạn">
        <p className="mb-1 text-2xs font-semibold uppercase tracking-wide text-brand-ink">
          Bạn <span className="font-normal normal-case text-ink-tertiary">· {formatTime(message.created_at)}</span>
        </p>
        {typeof text === 'string' && text ? <p className="whitespace-pre-wrap text-sm leading-relaxed">{text}</p> : null}
        {smiles ? <code className="mt-1 block break-all font-mono text-xs text-ink-secondary">{smiles}</code> : null}
        {batch ? <p className="mt-1 text-xs text-ink-secondary">{batch.length} SMILES gửi hàng loạt</p> : null}
        {image ? <p className="mt-1 text-xs text-ink-secondary">Đã gửi 1 ảnh cấu trúc.</p> : null}
      </section>
    );
  }

  return (
    <section aria-label="Câu trả lời của ToxAgent">
      <p className="mb-1.5 text-2xs font-semibold uppercase tracking-wide text-ink-tertiary">
        ToxAgent <span className="font-normal normal-case">· {formatTime(message.created_at)}</span>
      </p>
      {answer ? (
        <AnswerBlock
          sessionId={sessionId}
          answerId={answer.content.answer_id as string}
          runId={result?.content.run_id as string | undefined}
          print
        />
      ) : report ? (
        <p className="text-sm text-ink-secondary">Một báo cáo đã được tạo trong session này (xem trong ứng dụng).</p>
      ) : typeof text === 'string' && text ? (
        <p className="whitespace-pre-wrap text-sm leading-relaxed">{text}</p>
      ) : null}
    </section>
  );
}

function formatTime(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' });
}

/** The reader's own date, not UTC's: a file saved at 1 a.m. is not yesterday's. */
function today(): string {
  const now = new Date();
  const two = (n: number) => String(n).padStart(2, '0');
  return `${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}`;
}

/** True once the document is complete: the data is here, no request is in flight (checked several times
 * in a row, because a block that has just rendered starts its own requests), every picture has
 * loaded and the fonts are in. A page that does not settle in 30 s is offered anyway: a slow figure
 * should not hold a long session hostage. */
function useDocumentReady(loaded: boolean): boolean {
  const client = useQueryClient();
  const [ready, setReady] = useState(false);
  useEffect(() => {
    if (!loaded) {
      setReady(false);
      return undefined;
    }
    let cancelled = false;
    const started = Date.now();
    let quiet = 0;
    const tick = async () => {
      while (!cancelled && Date.now() - started < 30_000) {
        const pictures = [...document.images].every((img) => img.complete);
        quiet = client.isFetching() === 0 && pictures ? quiet + 1 : 0;
        if (quiet >= 4) break;
        await new Promise((resolve) => setTimeout(resolve, 150));
      }
      await document.fonts?.ready;
      if (!cancelled) setReady(true);
    };
    void tick();
    return () => {
      cancelled = true;
    };
  }, [client, loaded]);
  return ready;
}

/** The document is always light: a dark page prints as a block of ink. The reader's own preference is restored. */
function useLightTheme() {
  useEffect(() => {
    const root = document.documentElement;
    const wasDark = root.classList.contains('dark');
    root.classList.remove('dark');
    return () => {
      if (wasDark) root.classList.add('dark');
    };
  }, []);
}

/** A browser proposes the page title as the PDF's file name. */
function useDocumentTitle(title: string | null) {
  useEffect(() => {
    if (!title) return undefined;
    const previous = document.title;
    document.title = title;
    return () => {
      document.title = previous;
    };
  }, [title]);
}
