import React from 'react';

interface State {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, errorMessage: '' };
  }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, errorMessage: error.message || 'שגיאה בלתי צפויה בממשק.' };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#FBF9F5] text-[#1C1917] flex items-center justify-center p-6">
          <div className="max-w-xl w-full border border-[#E2DBD0] bg-[#F3EFE8] p-8 space-y-4">
            <h1 className="text-2xl font-serif font-medium text-[#9A3412]">אירעה שגיאה בטעינת המעבדה</h1>
            <p className="text-sm text-[#57534E] leading-relaxed font-mono break-words">
              {this.state.errorMessage}
            </p>
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, errorMessage: '' })}
              className="px-4 py-2 text-sm font-medium bg-[#1E3A8A] text-white hover:bg-[#1E3A8A]/90 transition-colors"
            >
              נסה שוב
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
