// The Sepia Cam tile in Quick Settings. It holds no settings of its own: it shows what sepiad reports.
import Atk from 'gi://Atk';
import Clutter from 'gi://Clutter';
import Cogl from 'gi://Cogl';
import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import GObject from 'gi://GObject';
import St from 'gi://St';

import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import {QuickMenuToggle, SystemIndicator} from 'resource:///org/gnome/shell/ui/quickSettings.js';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

import {HEIGHT, SOCK, WIDTH, preview, request} from './client.js';

const ROWS = {
    blur: ['Blur', {off: 'Off', standard: 'Standard', portrait: 'Portrait'}],
    edges: ['Edges', {low: 'Low', medium: 'Medium', crisp: 'Crisp', high: 'High'}],
    model: ['Model', {multiclass: 'Best quality', humanseg: 'Low power'}],
};

const SepiaToggle = GObject.registerClass(
class SepiaToggle extends QuickMenuToggle {
    _init() {
        super._init({title: 'Sepia Cam', iconName: 'camera-web-symbolic', menuButtonAccessibleName: 'Open Sepia Cam menu'});
        this._cancel = new Gio.Cancellable();  // everything this tile has in flight
        this._view = null;  // the running preview's own cancellable
        this._timer = 0;
        this._buttons = {};

        this.menu.setHeader('camera-web-symbolic', 'Sepia Cam');
        this._picture = new Clutter.Actor({x_expand: true, y_expand: true});
        this._frame = new St.Bin({
            style_class: 'sepia-preview',
            child: this._picture,  // its own actor, because St paints a background over content
            x_align: Clutter.ActorAlign.CENTER,
            accessible_role: Atk.Role.IMAGE,
            accessible_name: 'Camera preview',
        });
        this._rows = new St.BoxLayout({style_class: 'sepia-rows', orientation: Clutter.Orientation.VERTICAL});
        for (const [key, [title, choices]] of Object.entries(ROWS))
            this._rows.add_child(this._row(key, title, choices));
        this._status = new St.Label({style_class: 'sepia-status'});
        this._status.clutter_text.line_wrap = true;
        for (const actor of [this._frame, this._rows, this._status])
            this.menu.box.add_child(actor);

        this.connect('clicked', () => this._switch(!this.checked));
        this.menu.connect('open-state-changed', (_menu, open) => open ? this._opened() : this._closed());
        Main.panel.statusArea.quickSettings.menu.connectObject('open-state-changed',
            (_menu, open) => open && this.refresh(), this);

        // sepiad's socket appears and goes with it, however it was started or stopped
        this._monitor = Gio.File.new_for_path(SOCK).monitor_file(Gio.FileMonitorFlags.NONE, null);
        this._monitor.connect('changed', () => this._soon());
        this.connect('destroy', () => this._destroyed());
        this._show(null);
        this.refresh();
    }

    _row(key, title, choices) {
        const row = new St.BoxLayout({style_class: 'sepia-row'});
        row.add_child(new St.Label({text: title, style_class: 'sepia-label', y_align: Clutter.ActorAlign.CENTER}));
        this._buttons[key] = {};
        for (const [value, label] of Object.entries(choices)) {
            const button = new St.Button({
                label,
                style_class: 'sepia-choice',
                accessible_role: Atk.Role.RADIO_BUTTON,
                can_focus: true,
                x_expand: true,
                accessible_name: `${title}: ${label}`,
            });
            button.connect('clicked', () => this._set({[key]: value}));
            row.add_child(button);
            this._buttons[key][value] = button;
        }
        return row;
    }

    // state is sepiad's reply, or null when it isn't running
    _show(state) {
        this._state = state;
        this.checked = !!state;
        this._frame.visible = this._rows.visible = !!state;
        if (!state) {
            this.subtitle = null;
            this._status.text = this._error || 'Sepia Cam is off. Turn it on to use it in your apps.';
            return;
        }
        for (const [key, buttons] of Object.entries(this._buttons)) {
            for (const [value, button] of Object.entries(buttons))
                button.checked = state[key] === value;
        }
        for (const button of Object.values(this._buttons.model))
            button.reactive = !state.loading;
        const error = this._error || state.error;
        const blur = state.blur === 'off' ? 'Blur off' : ROWS.blur[1][state.blur];
        this.subtitle = state.error ? 'Camera problem' : state.app ? 'In use' : blur;
        this._status.text = state.loading ? `Loading ${ROWS.model[1][state.loading]}…`
            : error || (state.app ? 'In use by an app' : 'No app is using Sepia Cam');
    }

    refresh() {
        request({get: true}, this._cancel, state => {
            this._show(state);
            if (this.menu.isOpen && !this._view)
                this._startPreview();
        }, () => this._show(null));
    }

    // Once, shortly: the socket file shows up just before sepiad answers on it.
    _soon() {
        if (this._soonId)
            return;
        this._soonId = GLib.timeout_add(GLib.PRIORITY_DEFAULT, 300, () => {
            this._soonId = 0;
            this.refresh();
            return GLib.SOURCE_REMOVE;
        });
    }

    _set(change) {
        this._error = '';
        request({set: change}, this._cancel, reply => {
            if (reply.blur) {
                this._show(reply);
            } else {
                this._error = reply.error;
                this.refresh();
            }
        }, () => this.refresh());
        this.refresh();  // shows "Loading…" while the model compiles
    }

    // enable and disable, so that sepiad is in the same state after the next login
    _switch(on) {
        this._error = '';
        const proc = Gio.Subprocess.new(['systemctl', '--user', on ? 'enable' : 'disable', '--now', 'sepiad.service'],
            Gio.SubprocessFlags.STDERR_PIPE);
        proc.communicate_utf8_async(null, this._cancel, (p, res) => {
            try {
                const [, , err] = p.communicate_utf8_finish(res);
                if (!p.get_successful())
                    this._error = err.trim();
            } catch (e) {
                if (this._cancel.is_cancelled())
                    return;
                this._error = e.message;
            }
            if (this._error)
                Main.notifyError('Sepia Cam', this._error);
            this.refresh();
        });
    }

    _opened() {
        this._error = '';
        this.refresh();
        this._timer = GLib.timeout_add_seconds(GLib.PRIORITY_DEFAULT, 2, () => {
            this.refresh();
            return GLib.SOURCE_CONTINUE;
        });
    }

    _closed() {
        if (this._timer)
            GLib.source_remove(this._timer);
        this._timer = 0;
        this._view?.cancel();
        this._view = null;
        this._picture.content = null;  // never an old picture at the next opening
    }

    _startPreview() {
        const view = this._view = new Gio.Cancellable();
        const image = St.ImageContent.new_with_preferred_size(WIDTH, HEIGHT);
        const cogl = global.stage.context.get_backend().get_cogl_context();
        preview(view, bytes => {
            image.set_bytes(cogl, bytes, Cogl.PixelFormat.RGB_888, WIDTH, HEIGHT, WIDTH * 3);
            this._picture.content = image;
        }, () => {
            this._view = null;
            this._picture.content = null;
            this.refresh();
        });
    }

    _destroyed() {
        this._closed();
        this._cancel.cancel();
        this._monitor.cancel();
        if (this._soonId)
            GLib.source_remove(this._soonId);
    }
});

export default class SepiaExtension extends Extension {
    enable() {
        this._indicator = new SystemIndicator();
        this._indicator.quickSettingsItems.push(new SepiaToggle());
        Main.panel.statusArea.quickSettings.addExternalIndicator(this._indicator);
    }

    disable() {
        this._indicator.quickSettingsItems.forEach(item => item.destroy());
        this._indicator.destroy();
        this._indicator = null;
    }
}
