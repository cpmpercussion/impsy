"""impsy.interaction_config: Functions for using imps as an interactive music system. This version uses a config file instead of a CLI."""

import logging
import time
import datetime
import numpy as np
import queue
from threading import Thread
import click
from .utils import mdrnn_config, get_config_data, print_io
import impsy.impsio as impsio
from pathlib import Path
from pythonosc import udp_client, dispatcher, osc_server

np.set_printoptions(precision=2)

INTERACTION_MODES = {
    "callresponse": {  # user and model alternate control with RNN taking over after a threshold.
        "user_to_rnn": True,
        "rnn_to_rnn": False,
        "rnn_to_sound": False,
    },
    "polyphony": {  # user and model control at the same time, but model is not fed back into itself.
        "user_to_rnn": True,
        "rnn_to_rnn": False,
        "rnn_to_sound": True,
    },
    "battle": {  # user and model control at the same time but independently, with model fed back into itself.
        "user_to_rnn": False,
        "rnn_to_rnn": True,
        "rnn_to_sound": True,
    },
    "useronly": {  # user control only, for logging without a model loaded.
        "user_to_rnn": False,
        "rnn_to_rnn": False,
        "rnn_to_sound": False,
    },
}


def setup_logging(dimension: int, location="logs", delay_file_open=True):
    """Setup a log file and logging, requires a dimension parameter"""
    log_date = datetime.datetime.now().isoformat().replace(":", "-")[:19]
    log_name = f"{log_date}-{dimension}d-mdrnn.log"
    log_file = Path(location) / log_name
    # make sure logging directory exists.
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_format = "%(message)s"

    # Set up a specific logger for IMPSY
    file_handler = logging.FileHandler(log_file, delay=delay_file_open)
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(log_format)
    file_handler.setFormatter(formatter)
    logger = logging.getLogger("impsylogger")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(file_handler)

    click.secho(f"Logging enabled: {log_name}", fg="green")
    return logger


def log_interaction(source: str, values: np.ndarray, logger: logging.Logger):
    value_string = ",".join(map(str, values))
    logger.info(f"{datetime.datetime.now().isoformat()},{source},{value_string}")


def close_log(logger: logging.Logger):
    for handler in logger.handlers:
        logger.removeHandler(handler)
        handler.close()


def build_network(config: dict):
    """Build the MDRNN from config.

    For .tflite files the dimension, units, mixtures, and layers are introspected
    from the file. Other model types (.keras, .h5) and the dummy fallback use
    the [model] dimension/size from config.
    """
    from . import mdrnn

    model_file_str = config.get("model", {}).get("file")
    model_file = Path(model_file_str) if model_file_str else Path(".")

    if model_file.suffix == ".tflite" and model_file.exists():
        click.secho(f"MDRNN Loading from .tflite file: {model_file}", fg="green")
        model = mdrnn.TfliteMDRNN.from_file(model_file)
        click.secho(
            f"MDRNN: introspected dimension={model.dimension}, "
            f"units={model.n_hidden_units}, layers={model.n_layers}, "
            f"mixtures={model.n_mixtures}.",
            fg="green",
        )
    else:
        try:
            dimension = config["model"]["dimension"]
        except Exception:
            click.secho(
                "MDRNN: Couldn't find a dimension in your config. Please add one!",
                fg="red",
            )
            raise

        model_size = config.get("model", {}).get("size", "s")
        model_config = mdrnn_config(model_size)
        units = model_config["units"]
        mixtures = model_config["mixes"]
        layers = model_config["layers"]

        if model_file.suffix in (".keras", ".h5") and model_file.exists():
            click.secho(
                f"MDRNN Loading from .keras or .h5 file: {model_file}", fg="green"
            )
            model = mdrnn.KerasMDRNN(model_file, dimension, units, mixtures, layers)
        else:
            click.secho(f"MDRNN Loading dummy model: {model_file}", fg="yellow")
            model = mdrnn.DummyMDRNN(model_file, dimension, units, mixtures, layers)

    model.pi_temp = config["model"]["pitemp"]
    model.sigma_temp = config["model"]["sigmatemp"]
    click.secho("MDRNN Loaded.", fg="green")
    return model


class InteractionServer(object):
    """Interaction server class. Contains state and functions for the interaction loop."""

    def __init__(self, config: dict, log_location: str = "logs"):
        """Initialises the interaction server including loading the config from a config.toml file."""
        click.secho("Preparing IMPSY interaction server...", fg="yellow")
        self.config = config

        ## Load global variables from the config file.
        self.verbose = self.config["verbose"]
        self.dimension = self.config["model"][
            "dimension"
        ]  # retrieve dimension from the config file.
        self.mode = self.config["interaction"]["mode"]
        self.paused = False

        ## Set up log
        self.log_location = log_location
        self.logger = setup_logging(self.dimension, location=self.log_location)

        ## Set up IO.
        self.senders = []

        if "midi" in self.config:
            midi_sender = impsio.MIDIServer(
                self.config, self.construct_input_list, self.dense_callback
            )
            self.senders.append(midi_sender)

        if "websocket" in self.config:
            websocket_sender = impsio.WebSocketServer(
                self.config, self.construct_input_list, self.dense_callback
            )
            self.senders.append(websocket_sender)

        if "osc" in self.config:
            osc_sender = impsio.OSCServer(
                self.config,
                self.construct_input_list,
                self.dense_callback,
                command_callback=self.handle_command,
            )
            self.senders.append(osc_sender)

        if "serial" in self.config:
            self.senders.append(
                impsio.SerialServer(
                    self.config, self.construct_input_list, self.dense_callback
                )
            )

        if "serialmidi" in self.config:
            self.senders.append(
                impsio.SerialMIDIServer(
                    self.config, self.construct_input_list, self.dense_callback
                )
            )

        # connect all the senders
        for sender in self.senders:
            sender.connect()

        # Import MDRNN
        click.secho("Importing MDRNN.", fg="yellow")
        start_import = time.time()
        import impsy.mdrnn as mdrnn

        click.secho(
            f"Done in {round(time.time() - start_import, 2)}s.",
            fg="yellow",
        )

        # Interaction Loop Mapping
        if self.mode in INTERACTION_MODES:
            mode_mapping = INTERACTION_MODES[self.mode]
        else:
            click.secho(
                f"Warning: could not set {self.mode} mode, using default.", fg="yellow"
            )
            mode_mapping = INTERACTION_MODES["useronly"]
        click.secho(f"Config: {self.mode} mode.", fg="blue")
        self.user_to_rnn = mode_mapping["user_to_rnn"]
        self.rnn_to_rnn = mode_mapping["rnn_to_rnn"]
        self.rnn_to_sound = mode_mapping["rnn_to_sound"]

        # Set up runtime variables.
        self.interface_input_queue = queue.Queue()
        self.rnn_prediction_queue = queue.Queue()
        self.rnn_output_buffer = queue.Queue()
        self.last_user_interaction_time = time.time()
        self.last_user_interaction_data = mdrnn.random_sample(out_dim=self.dimension)
        self.rnn_prediction_queue.put_nowait(
            mdrnn.random_sample(out_dim=self.dimension)
        )
        self.call_response_mode = "call"
        self._reset_requested = False
        self._monitor_port = self.config.get("webui", {}).get("monitor_port", 4001)
        self._monitor_client = udp_client.SimpleUDPClient(
            "127.0.0.1", self._monitor_port
        )
        self._command_port = self.config.get("webui", {}).get("command_port", 4002)
        self._command_server = None
        self._command_thread = None
        self._start_command_listener()
        self.net = None  # populated in serve_forever; OSC commands tolerate None

    def handle_command(self, command: str, args: list):
        """Handle incoming commands from OSC or other sources."""
        if command == "mode" and args:
            new_mode = args[0]
            if new_mode in INTERACTION_MODES:
                self.mode = new_mode
                mode_mapping = INTERACTION_MODES[new_mode]
                self.user_to_rnn = mode_mapping["user_to_rnn"]
                self.rnn_to_rnn = mode_mapping["rnn_to_rnn"]
                self.rnn_to_sound = mode_mapping["rnn_to_sound"]
                self.call_response_mode = "call"
                click.secho(f"Mode changed to: {new_mode}", bg="blue", fg="white")
            else:
                click.secho(f"Unknown mode: {new_mode}", fg="red")
        elif command == "pause" and args:
            self.paused = bool(args[0])
            click.secho(
                f"{'Paused' if self.paused else 'Resumed'}", bg="yellow", fg="black"
            )
        elif command == "reset":
            # Reset will be handled in the prediction loop where we have access to the network
            self._reset_requested = True
            click.secho("LSTM reset requested", bg="red", fg="white")
        elif command == "sigmatemp" and args:
            if self.net is None:
                click.secho("Network not ready, sigmatemp not applied.", fg="yellow")
            else:
                self.net.sigma_temp = float(args[0])
                click.secho(
                    f"Sigma temp set to {self.net.sigma_temp}", bg="blue", fg="white"
                )
        elif command == "pitemp" and args:
            if self.net is None:
                click.secho("Network not ready, pitemp not applied.", fg="yellow")
            else:
                self.net.pi_temp = float(args[0])
                click.secho(f"Pi temp set to {self.net.pi_temp}", bg="blue", fg="white")
        elif command == "timescale" and args:
            self.config["model"]["timescale"] = float(args[0])
            click.secho(
                f"Timescale set to {self.config['model']['timescale']}",
                bg="blue",
                fg="white",
            )

    def _start_command_listener(self) -> None:
        """Bind a localhost OSC listener that mirrors /impsy/* commands into handle_command.

        Dedicated to the webui's /commands page so it works regardless of whether
        [osc] is configured for music IO. Bind failures are non-fatal: the run
        loop continues and external [osc] clients (e.g., Pd) can still drive
        commands through the OSCServer.
        """
        disp = dispatcher.Dispatcher()
        disp.map(
            "/impsy/mode",
            lambda addr, *args: (
                self.handle_command("mode", [str(args[0])]) if args else None
            ),
        )
        disp.map("/impsy/reset", lambda addr, *args: self.handle_command("reset", []))
        disp.map(
            "/impsy/pause",
            lambda addr, *args: (
                self.handle_command("pause", [int(args[0])]) if args else None
            ),
        )
        disp.map(
            "/impsy/sigmatemp",
            lambda addr, *args: (
                self.handle_command("sigmatemp", [float(args[0])]) if args else None
            ),
        )
        disp.map(
            "/impsy/pitemp",
            lambda addr, *args: (
                self.handle_command("pitemp", [float(args[0])]) if args else None
            ),
        )
        disp.map(
            "/impsy/timescale",
            lambda addr, *args: (
                self.handle_command("timescale", [float(args[0])]) if args else None
            ),
        )
        try:
            self._command_server = osc_server.ThreadingOSCUDPServer(
                ("127.0.0.1", self._command_port), disp
            )
            self._command_thread = Thread(
                target=self._command_server.serve_forever,
                name="webui_command_thread",
                daemon=True,
            )
            self._command_thread.start()
        except Exception as e:
            click.secho(
                f"Could not bind webui command listener on 127.0.0.1:{self._command_port}: {e}. "
                "The webui /commands page will not be able to send commands.",
                fg="yellow",
            )
            self._command_server = None
            self._command_thread = None

    def _stop_command_listener(self) -> None:
        if self._command_server is None:
            return
        self._command_server.shutdown()
        try:
            self._command_server.socket.close()
        except Exception:
            pass
        self._command_server = None
        self._command_thread = None

    def _broadcast_monitor(self, direction: str, values) -> None:
        """Send a copy of the latest in/out vector to the localhost monitor port.

        Failures are swallowed: a non-running webui must never break IMPSY.
        """
        addr = "/monitor/in" if direction == "in" else "/monitor/out"
        try:
            self._monitor_client.send_message(addr, list(values))
        except Exception:
            pass

    def send_back_values(self, output_values):
        """sends back sound commands to the MIDI/OSC/WebSockets outputs"""
        if self.paused:
            return
        output = np.minimum(np.maximum(output_values, 0), 1)
        self._broadcast_monitor("out", output)
        if self.verbose:
            print_io("out", output, "green")
        for sender in self.senders:
            sender.send(output)

    def dense_callback(self, values) -> None:
        """insert a dense input list into the interaction stream (e.g., when receiving OSC)."""
        values_arr = np.array(values)
        if self.mode == "callresponse":
            self.switch_to_call()  # stop the model's notes before any thru output
        self._broadcast_monitor("in", values_arr)
        if self.verbose:
            print_io("in", values_arr, "yellow")
        log_interaction("interface", values_arr, self.logger)
        dt = time.time() - self.last_user_interaction_time
        self.last_user_interaction_time = time.time()
        self.last_user_interaction_data = np.array([dt, *values_arr])
        assert (
            len(self.last_user_interaction_data) == self.dimension
        ), "Input is incorrect dimension. set dimension to %r" % len(
            self.last_user_interaction_data
        )
        # These values are accessed by the RNN in the interaction loop function.
        self.interface_input_queue.put_nowait(self.last_user_interaction_data)

    # Todo this is the "callback" for our IO functions.
    def construct_input_list(self, updates: list) -> list:
        """constructs a dense input list from a sparse format (e.g., when receiving MIDI).

        updates is a list of (index, value) pairs from one incoming message.
        One message is one interaction, even if it is mapped to several
        dimensions.
        """
        if self.mode == "callresponse":
            self.switch_to_call()  # stop the model's notes before any thru output
        # set up dense interaction list
        # copy: the previous vector may still be queued for the model.
        values = self.last_user_interaction_data[1:].copy()
        for index, value in updates:
            values[index] = value
        self._broadcast_monitor("in", values)
        # log
        if self.verbose:
            print_io("in", values, "yellow")
        log_interaction("interface", values, self.logger)
        # put it in the queue
        dt = time.time() - self.last_user_interaction_time
        self.last_user_interaction_time = time.time()
        self.last_user_interaction_data = np.array([dt, *values])
        assert (
            len(self.last_user_interaction_data) == self.dimension
        ), "Input is incorrect dimension, set dimension to %r" % len(
            self.last_user_interaction_data
        )
        # These values are accessed by the RNN in the interaction loop function.
        self.interface_input_queue.put_nowait(self.last_user_interaction_data)
        # Return new values
        output_values = np.minimum(np.maximum(values, 0), 1)
        if self.config["interaction"]["input_thru"]:
            # This is where outputs are sent via impsio objects.
            self.send_back_values(output_values)
        return output_values

    def make_prediction(self, neural_net):
        """Part of the interaction loop: reads input, makes predictions, outputs results"""
        # First deal with user --> MDRNN prediction
        if self.user_to_rnn and not self.interface_input_queue.empty():
            item = self.interface_input_queue.get(block=True, timeout=None)
            rnn_output = neural_net.generate(item)
            if self.rnn_to_sound:
                self.rnn_output_buffer.put_nowait(rnn_output)
            self.interface_input_queue.task_done()

        # Now deal with MDRNN --> MDRNN prediction.
        if (
            self.rnn_to_rnn
            and self.rnn_output_buffer.empty()
            and not self.rnn_prediction_queue.empty()
        ):
            item = self.rnn_prediction_queue.get(block=True, timeout=None)
            rnn_output = neural_net.generate(item)
            self.rnn_output_buffer.put_nowait(
                rnn_output
            )  # put it in the playback queue.
            self.rnn_prediction_queue.task_done()

    def monitor_user_action(self):
        """Handles changing responsibility in Call-Response mode."""
        # Check when the last user interaction was
        dt = time.time() - self.last_user_interaction_time
        if dt > self.config["interaction"]["threshold"]:
            # switch to response modes.
            self.user_to_rnn = False
            self.rnn_to_rnn = True
            self.rnn_to_sound = True
            if self.call_response_mode == "call":
                click.secho("switching to response.", bg="red", fg="black")
                self.call_response_mode = "response"
                while not self.rnn_prediction_queue.empty():
                    # Make sure there's no inputs waiting to be predicted.
                    self.rnn_prediction_queue.get()
                    self.rnn_prediction_queue.task_done()
                self.rnn_prediction_queue.put_nowait(
                    self.last_user_interaction_data
                )  # prime the RNN queue
        else:
            self.switch_to_call()

    def switch_to_call(self):
        """Hands control back to the user in Call-Response mode.

        Called when the user plays (before their input is sent thru) and from
        monitor_user_action. Leaving response mode drops the model's queued
        output and turns off any notes it left sounding.
        """
        self.user_to_rnn = True
        self.rnn_to_rnn = False
        self.rnn_to_sound = False
        if self.call_response_mode == "response":
            click.secho("switching to call.", bg="blue", fg="black")
            self.call_response_mode = "call"
            # Make sure there's no actions waiting to be synthesised.
            # The playback thread reads this queue too, so don't block on it.
            while True:
                try:
                    self.rnn_output_buffer.get_nowait()
                    self.rnn_output_buffer.task_done()
                except queue.Empty:
                    break
            self.send_note_offs()

    def send_note_offs(self):
        """Turns off any notes left sounding on the MIDI outputs."""
        for sender in self.senders:
            if hasattr(sender, "send_midi_note_offs"):
                sender.send_midi_note_offs()

    def prepare_rnn_playback(self, item):
        """Turns a model output [dt, x_1, ..., x_n] into (seconds to wait, values to play, next model input).

        timescale only changes playback speed: the model is fed back its own
        (clamped) dt, not the scaled one, so it keeps seeing the timing it
        was trained on.
        """
        dt = max(item[0], 0.001)  # stop accidental minus and zero dt.
        x_pred = np.minimum(np.maximum(item[1:], 0), 1)
        wait = dt * self.config["model"]["timescale"]
        return wait, x_pred, np.concatenate([np.array([dt]), x_pred])

    def playback_rnn_loop(self):
        """Plays back RNN notes from its buffer queue. This loop blocks and should run in a separate thread."""
        while True:
            item = self.rnn_output_buffer.get(
                block=True, timeout=None
            )  # Blocks until next item is available.
            wait, x_pred, feedback = self.prepare_rnn_playback(item)
            time.sleep(wait)  # wait until time to play the sound
            # put last played in queue for prediction.
            self.rnn_prediction_queue.put_nowait(feedback)
            if self.rnn_to_sound:
                # Send predictions to outputs via impsio objects
                self.send_back_values(x_pred)
                if self.config["log_predictions"]:
                    log_interaction("rnn", x_pred, self.logger)
            self.rnn_output_buffer.task_done()

    def shutdown(self):
        """Close IO and logs and prepare to exit."""
        for sender in self.senders:
            sender.disconnect()
        self._stop_command_listener()
        close_log(self.logger)

    def interaction_step(self):
        """One pass of the interaction loop: predict, read inputs, update call-response."""
        # Handle LSTM reset requests from OSC commands
        if self._reset_requested:
            self.net.reset_lstm_states()
            self._reset_requested = False
            click.secho("LSTM states reset.", fg="green")
        if not self.paused:
            self.make_prediction(self.net)
        # Inputs are read in every mode: MIDI and serial are polled here, so
        # skipping this means nothing is logged or heard from them.
        for sender in self.senders:
            sender.handle()
        if self.mode == "callresponse":
            self.monitor_user_action()

    def serve_forever(self):
        """Run the interaction server opening required IO."""
        click.secho("Preparing MDRNN.", fg="yellow")
        self.net = build_network(self.config)

        # Threads
        click.secho("Preparing MDRNN thread.", fg="yellow")
        rnn_thread = Thread(
            target=self.playback_rnn_loop, name="rnn_player_thread", daemon=True
        )

        # Start threads and run IO loop
        try:
            rnn_thread.start()
            click.secho("RNN Thread Started", fg="green")
            while True:
                self.interaction_step()
        except KeyboardInterrupt:
            click.secho("\nCtrl-C received... exiting.", fg="red")
            rnn_thread.join(timeout=1.0)
            self.shutdown()
        finally:
            click.secho("\nIMPSY has shut down. Bye!", fg="red")


def _apply_cli_overrides(config_data: dict, overrides: dict) -> dict:
    """Apply CLI overrides onto a config dict in place.

    `overrides` keys are dotted paths into config_data (e.g. "interaction.mode",
    "model.file"). Values of None are skipped, so omitting a CLI flag preserves
    whatever the config file already had.
    """
    for dotted, value in overrides.items():
        if value is None:
            continue
        keys = dotted.split(".")
        cursor = config_data
        for key in keys[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[keys[-1]] = value
    return config_data


@click.command(name="run")
@click.option(
    "--config", "-c", default="config.toml", help="Path to a .toml configuration file."
)
@click.option("--logdir", "-l", default="logs", help="Path to a directory for logs.")
@click.option(
    "--dimension",
    "-d",
    type=int,
    default=None,
    help="Override [model] dimension. Only used for the dummy fallback; .tflite files self-report.",
)
@click.option(
    "--mode",
    type=click.Choice(["callresponse", "polyphony", "battle", "useronly"]),
    default=None,
    help="Override [interaction] mode.",
)
@click.option(
    "--threshold",
    type=float,
    default=None,
    help="Override [interaction] threshold (call-response delay in seconds).",
)
@click.option(
    "--input-thru/--no-input-thru",
    "input_thru",
    default=None,
    help="Override [interaction] input_thru.",
)
@click.option(
    "--sigma-temp",
    "sigma_temp",
    type=float,
    default=None,
    help="Override [model] sigmatemp.",
)
@click.option(
    "--pi-temp", "pi_temp", type=float, default=None, help="Override [model] pitemp."
)
@click.option(
    "--timescale",
    type=float,
    default=None,
    help="Override [model] timescale.",
)
@click.option(
    "--verbose/--quiet", "verbose", default=None, help="Override top-level verbose."
)
@click.option(
    "--log-input/--no-log-input",
    "log_input",
    default=None,
    help="Override top-level log_input.",
)
@click.option(
    "--log-predictions/--no-log-predictions",
    "log_predictions",
    default=None,
    help="Override top-level log_predictions.",
)
@click.argument(
    "model_file",
    required=False,
    type=click.Path(exists=True, dir_okay=False),
)
def run(
    config: str,
    logdir: str,
    dimension,
    mode,
    threshold,
    input_thru,
    sigma_temp,
    pi_temp,
    timescale,
    verbose,
    log_input,
    log_predictions,
    model_file,
):
    """Run IMPSY interaction system with MIDI, WebSockets, and OSC.

    MODEL_FILE is an optional positional .tflite file; if given it overrides
    [model] file in the config. With no model file (and none in config), IMPSY
    runs the dummy network so you can collect interaction logs.
    """
    click.secho("IMPSY Starting up...", fg="blue")
    config_data = get_config_data(config)
    _apply_cli_overrides(
        config_data,
        {
            "model.file": model_file,
            "model.dimension": dimension,
            "model.sigmatemp": sigma_temp,
            "model.pitemp": pi_temp,
            "model.timescale": timescale,
            "interaction.mode": mode,
            "interaction.threshold": threshold,
            "interaction.input_thru": input_thru,
            "verbose": verbose,
            "log_input": log_input,
            "log_predictions": log_predictions,
        },
    )
    interaction_server = InteractionServer(config_data, log_location=logdir)
    interaction_server.serve_forever()
