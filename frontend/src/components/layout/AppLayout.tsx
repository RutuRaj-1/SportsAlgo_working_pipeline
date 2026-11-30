// frontend/src/components/layout/AppLayout.tsx
import React from 'react'
import { Outlet } from 'react-router-dom'
import { Sidebar } from './Sidebar'
import { Navbar } from './Navbar'

export const AppLayout: React.FC = () => {
  return (
    <div className="flex min-h-screen bg-[#070A0F] text-slate-100 font-sans selection:bg-rose-900 selection:text-white">
      <Sidebar />
      <div className="flex-1 flex flex-col min-w-0">
        <Navbar />
        <main className="flex-1 p-6 lg:p-8 max-w-[1600px] w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
