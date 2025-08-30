
import React from "react";
import { Link } from "react-router-dom";

const About: React.FC = () => {
  return (
    <div className="flex flex-col items-center justify-center min-h-screen bg-gray-50">
      <h1 className="text-4xl font-bold text-green-600 mb-4">About Page</h1>
      <p className="text-gray-700 mb-6 text-lg max-w-md text-center">
        This is the About page of our React TypeScript project.  
        We are using TailwindCSS for styling and React Router for navigation.
      </p>
      <Link
        to="/"
        className="px-4 py-2 bg-green-500 text-white rounded-lg shadow hover:bg-green-600 transition"
      >
        Back to Home
      </Link>
    </div>
  );
};

export default About;
