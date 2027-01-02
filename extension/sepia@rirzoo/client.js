// Talks to sepiad over its socket (sepiacam/control.py has the protocol). Never blocks the shell.
import Gio from 'gi://Gio';
import GLib from 'gi://GLib';

export const SOCK = GLib.build_filenamev([GLib.get_user_runtime_dir(), 'sepia.sock']);
export const [WIDTH, HEIGHT] = [480, 270];  // PREVIEW in sepiacam/control.py
const FRAME = WIDTH * HEIGHT * 3;

// Connect, send one request, and hand the connection to onReady(conn).
function open(req, cancellable, onReady, onError) {
    const fail = e => cancellable.is_cancelled() || onError(e);
    new Gio.SocketClient().connect_async(Gio.UnixSocketAddress.new(SOCK), cancellable, (client, res) => {
        let conn;
        try {
            conn = client.connect_finish(res);
        } catch (e) {
            fail(e);
            return;
        }
        const line = new GLib.Bytes(new TextEncoder().encode(`${JSON.stringify(req)}\n`));
        conn.get_output_stream().write_bytes_async(line, GLib.PRIORITY_DEFAULT, cancellable, (out, r) => {
            try {
                out.write_bytes_finish(r);
                onReady(conn);
            } catch (e) {
                conn.close_async(GLib.PRIORITY_DEFAULT, null, null);
                fail(e);
            }
        });
    });
}

// One request, one reply.
export function request(req, cancellable, onReply, onError) {
    open(req, cancellable, conn => {
        const input = Gio.DataInputStream.new(conn.get_input_stream());
        input.read_line_async(GLib.PRIORITY_DEFAULT, cancellable, (s, r) => {
            let reply;
            try {
                const [line] = s.read_line_finish_utf8(r);
                reply = JSON.parse(line);
                if (!reply)
                    throw new Error('sepiad closed the connection');
            } catch (e) {
                if (!cancellable.is_cancelled())
                    onError(e);
                return;
            } finally {
                conn.close_async(GLib.PRIORITY_DEFAULT, null, null);
            }
            onReply(reply);
        });
    }, onError);
}

// RGB frames as GLib.Bytes, until the cancellable is cancelled. sepiad keeps the webcam on for exactly this long.
export function preview(cancellable, onFrame, onError) {
    open({preview: true}, cancellable, conn => {
        const input = new Gio.BufferedInputStream({base_stream: conn.get_input_stream(), buffer_size: FRAME});
        const next = () => input.fill_async(-1, GLib.PRIORITY_DEFAULT, cancellable, (s, r) => {
            try {
                if (s.fill_finish(r) <= 0)
                    throw new Error('sepiad closed the connection');
                if (s.get_available() === FRAME)
                    onFrame(s.read_bytes(FRAME, null));
            } catch (e) {
                conn.close_async(GLib.PRIORITY_DEFAULT, null, null);
                if (!cancellable.is_cancelled())
                    onError(e);
                return;
            }
            next();
        });
        next();
    }, onError);
}
