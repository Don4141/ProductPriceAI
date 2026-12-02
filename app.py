import logging
import queue
import threading
import math
import time
import re
import html
import inspect

from collections import deque

import gradio as gr
import plotly.graph_objects as go

from agents.ensemble_agent import EnsembleAgent


# ============================================================
# Logging Handler
# ============================================================

DASHBOARD_CSS = '\n.gradio-container {background:#f7faff !important; color:#10254b; max-width:1600px !important; margin:auto;}\n.hero {background:linear-gradient(110deg,#103b70,#347fb9);color:white;border-radius:12px;padding:22px;text-align:center;}\n.hero strong {font-size:34px;letter-spacing:-1px;}\n.hero span {font-size:20px;border-left:2px solid #ffffff99;padding-left:16px;margin-left:16px;}\n.hero p {margin:10px 0 0;color:white;font-size:15px;}\n#dashboard {gap:16px;align-items:flex-start;}\n.panel {background:white !important;border:1px solid #c4d3e7 !important;border-radius:12px !important;overflow:hidden;padding:10px !important;}\n.panel-title {background:linear-gradient(100deg,#e0ebf9,#f0f5fc);color:#10254b;font-size:20px;font-weight:750;margin:0;padding:12px;border-radius:7px;}\n#predict-button {background:#ff7900 !important;color:white !important;border:none !important;align-self:center;font-weight:700;min-height:48px;}\n.price-summary {display:grid;grid-template-columns:1.25fr .8fr 1.1fr;gap:10px;background:#e3effc;border:1px solid #9fc6f3;border-radius:12px;padding:18px 12px;color:#10254b;}\n.price-summary>div {display:flex;flex-direction:column;gap:8px;min-width:0;}\n.price-summary>div+div {border-left:1px solid #a9bdd7;padding-left:12px;}\n.price-summary span {font-size:14px;font-weight:600;}\n.price-summary strong {font-size:clamp(24px,3vw,44px);color:#073b79;line-height:1.1;}\n.price-summary b {font-size:clamp(14px,1.8vw,25px);overflow-wrap:anywhere;}\n.difference {color:#164e36;}\n.timeline {max-height:440px;overflow:auto;padding:4px;}\n.event {display:flex;gap:10px;background:#edf3fa;border-radius:8px;margin:6px 0;padding:10px;color:#10254b;font-size:13px;overflow-wrap:anywhere;}\n.event-dot {flex:0 0 22px;height:22px;border-radius:50%;background:#6482a4;color:white;text-align:center;line-height:22px;}\n.event-dot.done {background:#169447;}\n.event small {color:#60738d;}\n.empty {padding:24px;color:#60738d;}\n.history-scroll {max-height:350px;overflow:auto;}\n.history-table {width:100%;border-collapse:collapse;font-size:13px;color:#10254b;background:white;}\n.history-table th {background:#123f70;color:white;text-align:left;padding:10px;position:sticky;top:0;}\n.history-table td {padding:10px;border-bottom:1px solid #dce5f1;overflow-wrap:anywhere;}\n.history-table td:nth-child(2) {background:#e6f0fc;font-weight:700;}\n.history-table td:last-child {font-weight:700;}\n.dashboard-footer {background:#e5edf8;color:#334b69;text-align:center;border-radius:8px;padding:12px;font-size:13px;}\n@media(max-width:700px){.hero span{display:block;border:0;margin:8px 0 0;padding:0}.price-summary{grid-template-columns:1fr}.price-summary>div+div{border-left:0;border-top:1px solid #a9bdd7;padding:8px 0 0}}\n'


class QueueHandler(logging.Handler):
    """Capture agent execution logs for display in the UI."""

    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record):
        message = self.format(record)

        # Remove ANSI color codes from console log messages
        message = re.sub(r"\x1b\[[0-9;]*m", "", message)

        self.log_queue.put(message)


# ============================================================
# ProductPrice.ai Application
# ============================================================

class App:
    """
    Interactive Gradio interface for the ProductPrice.ai
    multi-agent ensemble price prediction framework.
    """

    def __init__(self, collection):
        """Initialize the application with an existing collection."""

        self.collection = collection
        self.agent = None

    # --------------------------------------------------------
    # Ensemble Agent Initialization
    # --------------------------------------------------------

    def get_agent(self):
        """Initialize the Ensemble Agent once and reuse it."""

        if self.agent is None:

            print("Initializing Ensemble Agent...", flush=True)

            self.agent = EnsembleAgent(self.collection)

            print("Ensemble Agent initialized.", flush=True)

        return self.agent

    # --------------------------------------------------------
    # Product Price Comparison
    # --------------------------------------------------------

    def price_plot(self, estimate=None, listed_price=None):
        """Compare available prices using horizontal bars."""
        labels, prices, colors = [], [], []
        for label, price, color in [
            ("Estimated Price", estimate, "#0863c7"),
            ("Listed Price", listed_price, "#647b98")
        ]:
            if price is not None:
                labels.append(label)
                prices.append(price)
                colors.append(color)
        fig = go.Figure(go.Bar(
            x=prices, y=labels, orientation="h", marker_color=colors,
            text=[f"${p:,.2f}" for p in prices], textposition="auto",
            textfont=dict(color="white", size=15),
            hovertemplate="%{y}: $%{x:,.2f}<extra></extra>"
        ))
        fig.update_layout(
            template="plotly_white", height=205, showlegend=False,
            margin=dict(l=125, r=25, t=12, b=45),
            xaxis=dict(title="Price (USD)", rangemode="tozero"),
            yaxis=dict(autorange="reversed"), bargap=0.32,
            font=dict(color="#10254b", size=13),
            paper_bgcolor="white", plot_bgcolor="white"
        )
        return fig

    @staticmethod
    def result_cards(estimate="—", listed=None, comparison="—"):
        """Render escaped, dynamically updated price summary cards."""
        listed_text = f"${listed:,.2f}" if listed else "—"
        difference = comparison.removeprefix("Listed − Estimated: ")
        return f'''<div class="price-summary">
          <div><span>Estimated Product Price</span><strong>{html.escape(estimate)}</strong></div>
          <div><span>Listed Price</span><b>{listed_text}</b></div>
          <div><span>Listed − Estimated</span><b class="difference">{html.escape(difference)}</b></div>
        </div>'''

    @staticmethod
    def render_logs(raw):
        """Present observed agent events without inventing predictions."""
        if not raw:
            return '<div class="empty">Agent execution will appear here.</div>'
        rows = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            match = re.match(r"^\[([^]]+)\]\s*\[([^]]+)\]\s*(.*)$", line)
            if match:
                stamp, agent, message = match.groups()
                title = html.escape(agent)
                detail = html.escape(message)
                stamp = html.escape(stamp)
            else:
                title, detail, stamp = "Execution", html.escape(line), ""
            done = any(word in line.lower() for word in ("completed", "complete", "returning", "pre-processed"))
            icon = "✓" if done else "•"
            rows.append(f'<div class="event"><span class="event-dot {"done" if done else ""}">{icon}</span><div><b>{title}</b> <small>{stamp}</small><div>{detail}</div></div></div>')
        return '<div class="timeline">' + ''.join(rows) + '</div>'

    @staticmethod
    def render_history(history):
        """Render session history with escaped product descriptions."""
        def money(value, signed=False):
            if value is None:
                return "—"
            return f"${value:+,.2f}" if signed else f"${value:,.2f}"
        rows = []
        for description, estimate, listed, difference in history or []:
            rows.append(f'<tr><td>{html.escape(str(description))}</td><td>{money(estimate)}</td><td>{money(listed)}</td><td>{money(difference, True)}</td></tr>')
        return '<div class="history-scroll"><table class="history-table"><thead><tr><th>Product Description</th><th>Estimated Price (USD)</th><th>Listed Price (USD)</th><th>Difference (USD)</th></tr></thead><tbody>' + (''.join(rows) or '<tr><td colspan="4">No predictions yet.</td></tr>') + '</tbody></table></div>'

    def dashboard_callback(self, callback, description, listed_price, history):
        """Adapt existing six-output callbacks to the styled dashboard."""
        result = callback(description, listed_price, history)
        updates = [result] if isinstance(result, tuple) else result
        for estimate, comparison, logs, plot, table, state in updates:
            # Preserve Gradio skip updates from the original generator.
            history_html = gr.skip() if isinstance(table, dict) else self.render_history(table)
            shown_listed = listed_price if callback == self.predict and listed_price and math.isfinite(listed_price) and listed_price > 0 else None
            yield (self.result_cards(estimate, shown_listed, comparison),
                   self.render_logs(logs), plot, history_html, state)

    # --------------------------------------------------------
    # Diagnostic Test: Static Output Rendering
    # --------------------------------------------------------

    def test_prediction(self, description, listed_price, history):
        """
        Test Gradio output rendering without executing the agents.
        """

        print("Static output test started.", flush=True)

        estimate = 123.03
        history = list(history or [])

        history.append([
            "[TEST] " + (description or "Example product"),
            estimate,
            None,
            None
        ])

        print("Returning static test outputs.", flush=True)

        return (
            f"${estimate:,.2f}",
            "Diagnostic test — not a model prediction.",
            "Static output rendering test completed.",
            self.price_plot(estimate),
            history,
            history
        )

    # --------------------------------------------------------
    # Diagnostic Test: Generator Streaming
    # --------------------------------------------------------

    def test_streaming(self, description, listed_price, history):
        """
        Test generator-based streaming independently of inference.
        """

        print("Generator streaming test started.", flush=True)

        yield (
            "Testing...",
            "",
            "Testing generator streaming...",
            gr.skip(),
            gr.skip(),
            gr.skip()
        )

        time.sleep(2)

        print("Returning generator test outputs.", flush=True)

        yield (
            "$123.03",
            "Diagnostic test — not a model prediction.",
            "Generator streaming completed successfully.",
            self.price_plot(123.03),
            gr.skip(),
            gr.skip()
        )

    # --------------------------------------------------------
    # Product Price Prediction and Execution Logging
    # --------------------------------------------------------

    def predict(self, description, listed_price, history):
        """
        Execute ensemble inference and stream agent execution
        logs and prediction results to the Gradio interface.
        """

        print("Prediction callback started.", flush=True)

        # Validate product description
        description = (description or "").strip()

        if not description:
            raise gr.Error("Please enter a product description.")

        # Treat zero as an unspecified listed price
        if listed_price == 0:
            listed_price = None

        # Validate listed price when provided
        if listed_price is not None:
            if not math.isfinite(listed_price) or listed_price <= 0:
                raise gr.Error("Enter a valid positive listed price.")

        history = list(history or [])

        # Initialize queues for logs and prediction results
        log_queue = queue.Queue()
        result_queue = queue.Queue()

        # Retain only the most recent 100 displayed log messages
        logs = deque(maxlen=100)

        # Configure temporary logging handler
        handler = QueueHandler(log_queue)

        handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s] %(message)s",
                datefmt="%H:%M:%S"
            )
        )

        logger = logging.getLogger()
        previous_level = logger.level

        logger.setLevel(logging.INFO)
        logger.addHandler(handler)

        def worker():
            """Execute ensemble inference in a background thread."""

            try:
                print("Background inference started.", flush=True)

                estimate = float(
                    self.get_agent().price(description)
                )

                # Validate the predicted price
                if not math.isfinite(estimate) or estimate <= 0:
                    raise ValueError("Invalid price estimate.")

                result_queue.put((estimate, None))

                print(
                    f"Background inference completed: ${estimate:,.2f}",
                    flush=True
                )

            except Exception as error:
                logger.exception("Product price prediction failed.")
                result_queue.put((None, error))

        thread = threading.Thread(
            target=worker,
            daemon=True
        )

        try:

            # Display the initial status before starting inference
            yield (
                "Predicting...",
                "",
                "Initializing prediction framework...",
                gr.skip(),
                gr.skip(),
                gr.skip()
            )

            print("Initial UI update yielded.", flush=True)

            # Start background inference
            thread.start()

            # Stream agent execution logs during inference
            while thread.is_alive() or not log_queue.empty():

                try:
                    message = log_queue.get(timeout=0.2)
                    logs.append(message)

                except queue.Empty:
                    continue

                # Collect available messages before updating the UI
                while True:
                    try:
                        logs.append(log_queue.get_nowait())

                    except queue.Empty:
                        break

                yield (
                    "Predicting...",
                    "",
                    "\n".join(logs),
                    gr.skip(),
                    gr.skip(),
                    gr.skip()
                )

            thread.join()

            print("Background worker finished.", flush=True)

            # Retrieve the completed prediction
            try:
                estimate, error = result_queue.get_nowait()

            except queue.Empty:
                raise RuntimeError("No prediction result returned.")

            # Handle unsuccessful predictions
            if error is not None:
                raise RuntimeError("Ensemble inference failed.") from error

            # Calculate the difference between listed and estimated prices
            difference = (
                listed_price - estimate
                if listed_price is not None
                else None
            )

            comparison = "No listed price provided."

            if difference is not None:

                percentage = 100 * difference / estimate

                comparison = (
                    f"Listed − Estimated: ${difference:+,.2f}"
                    f" ({percentage:+.2f}%)"
                )

            # Record the completed prediction
            history.append([
                description,
                round(estimate, 2),
                listed_price,
                round(difference, 2)
                if difference is not None
                else None
            ])

            logs.append(
                f"ProductPrice.ai completed - "
                f"estimated price: ${estimate:,.2f}"
            )

            # Generate the final comparison plot
            print("Generating comparison plot...", flush=True)

            figure = self.price_plot(estimate, listed_price)

            print("Comparison plot generated.", flush=True)
            print("Returning prediction outputs to Gradio...", flush=True)

            # Return the final prediction and updated interface
            yield (
                f"${estimate:,.2f}",
                comparison,
                "\n".join(logs),
                figure,
                history,
                history
            )

            print("Final generator yield resumed.", flush=True)

        except Exception as error:

            logger.exception("Gradio prediction callback failed.")

            logs.append(
                "Prediction failed. Check the Colab console for details."
            )

            yield (
                "Prediction failed",
                "",
                "\n".join(logs),
                gr.skip(),
                gr.skip(),
                gr.skip()
            )

            raise gr.Error(
                "Unable to complete the prediction. "
                "Check the Colab console for details."
            ) from error

        finally:

            # Remove the temporary logging handler
            logger.removeHandler(handler)
            logger.setLevel(previous_level)
            handler.close()

            print("Prediction callback cleanup completed.", flush=True)

    # --------------------------------------------------------
    # Gradio User Interface
    # --------------------------------------------------------

    def build(self, mode="production"):
        """Build the responsive two-column prediction dashboard."""
        callbacks = {"production": self.predict, "static": self.test_prediction,
                     "streaming": self.test_streaming}
        if mode not in callbacks:
            raise ValueError(f"Unsupported application mode: {mode}")

        options = {"title": "ProductPrice.ai", "fill_width": True}
        if "css" in inspect.signature(gr.Blocks).parameters:
            options["css"] = DASHBOARD_CSS
        with gr.Blocks(**options) as ui:
            history = gr.State([])
            gr.HTML('''<header class="hero"><div><strong>ProductPrice.ai</strong>
                <span>Multi-Agent AI Price Prediction Framework</span></div>
                <p>Fine-tuned Llama 3.2-3B · GPT-5.1 with RAG · Artificial Neural Network</p></header>''')
            if mode != "production":
                gr.Markdown(f"**Diagnostic mode: {mode.upper()}** — no predictive models are executed.")
            with gr.Row(elem_id="dashboard", equal_height=False):
                with gr.Column(scale=5, min_width=320):
                    with gr.Group(elem_classes=["panel"]):
                        gr.HTML('<h2 class="panel-title">✎ Product Description</h2>')
                        description = gr.Textbox(show_label=False, lines=4,
                            placeholder="Enter product name, brand, features and specifications...")
                        with gr.Row():
                            listed_price = gr.Number(label="Listed Price (USD)", value=0,
                                minimum=0, info="0 = unknown", precision=2)
                            predict_button = gr.Button("▶ Predict Price", variant="primary", elem_id="predict-button")
                    with gr.Group(elem_classes=["panel"]):
                        gr.HTML('<h2 class="panel-title">▤ Agent Execution Log</h2>')
                        logs = gr.HTML(self.render_logs(""))
                with gr.Column(scale=7, min_width=320):
                    summary = gr.HTML(self.result_cards())
                    with gr.Group(elem_classes=["panel"]):
                        gr.HTML('<h2 class="panel-title">▥ Product Price Comparison</h2>')
                        plot = gr.Plot(value=self.price_plot(), show_label=False)
                    with gr.Group(elem_classes=["panel"]):
                        gr.HTML('<h2 class="panel-title">◷ Prediction History</h2>')
                        history_table = gr.HTML(self.render_history([]))
            gr.HTML('<footer class="dashboard-footer">AI-generated price estimates · Not verified real-time retail prices</footer>')

            def run_prediction(description, listed_price, history):
                yield from self.dashboard_callback(callbacks[mode], description, listed_price, history)

            predict_button.click(fn=run_prediction,
                inputs=[description, listed_price, history],
                outputs=[summary, logs, plot, history_table, history],
                concurrency_limit=1, show_progress="hidden")
        return ui

    # --------------------------------------------------------
    # Application Launch
    # --------------------------------------------------------

    def run(self, share=False, auth=None, mode="production"):
        """Launch the ProductPrice.ai Gradio application."""

        ui = self.build(mode=mode).queue()
        options = {}
        if "css" in inspect.signature(ui.launch).parameters:
            options["css"] = DASHBOARD_CSS
        return ui.launch(
            **options,
            share=share,
            auth=auth,
            inbrowser=False,
            debug=True,
            show_error=True
        )