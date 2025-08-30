import React from "react";
import { Link } from "react-router-dom";

const Home: React.FC = () => {
  return (
    <div className="flex flex-col items-center justify-center min-h-screen bg-gray-100">
      <h1 className="text-4xl font-bold text-blue-600 mb-4">Home Page</h1>
      <p className="text-gray-700 mb-6 text-lg">
        Welcome to our React + TypeScript + Tailwind app!
      </p>
      <Link
        to="/about"
        className="px-4 py-2 bg-blue-500 text-white rounded-lg shadow hover:bg-blue-600 transition"
      >
        Go to About
      </Link>
    </div>
  );
};

export default Home;
