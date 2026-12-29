// If a page crashes, show a message instead of a blank screen.

import { Component } from "react";

export default class SafetyNet extends Component {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  startAgain = () => {
    sessionStorage.clear(); // forget the recording, in case it caused the problem
    window.location.hash = "";
    window.location.reload();
  };

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="crash" role="alert">
        <h1>Something went wrong on this page</h1>
        <p>Do not rely on any alert you saw before this message. Your saved predictions are safe.</p>
        <button className="primary" onClick={this.startAgain}>Start again</button>
      </div>
    );
  }
}
